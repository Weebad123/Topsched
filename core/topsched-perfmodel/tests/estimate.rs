//! Whole-step estimates on the hand-built mini cluster, against
//! hand-computed nanosecond values.
//!
//! See `common::mini` for the cluster. Its paths, checked in
//! `tests/links.rs`, are:
//!
//! | Pair | Tier | Mbps | Oversubscription |
//! | --- | --- | --- | --- |
//! | 0–1, 4–5, 6–7 | Nvlink | 7 200 000 | — |
//! | 2–3 | Nvlink | 3 600 000 | — |
//! | 0–2, 1–3 | Leaf | 400 000 | — |
//! | 0–4, 1–5, 2–4 | Spine | 266 666 | 15 000 |
//! | 2–6, 4–6 | Core | 200 000 | 20 000 |
//! | x–7 across leaves | Core | 100 000 | 20 000 |
//!
//! Default parameters throughout: Nvlink α 1 000 e 8 000, Leaf 3 000 /
//! 9 000, Spine 5 000 / 9 000, Core 7 000 / 8 500, tree below 1 MiB.
//! Transfer of `x` bytes is `x × 8×10⁷ / (B × e)`, rounded down once.

mod common;

use common::{gpus, mini, profile, MIB};
use topsched_model::ids::GpuId;
use topsched_model::shape::{Collective, ParallelDim, ParallelismShape};
use topsched_perfmodel::estimate::{compare_bp, estimate, DimCost, Estimator, GroupRef};
use topsched_perfmodel::{PerfContext, PerfError, PerfParams, StepEstimate, Tier};

fn ctx() -> PerfContext {
    PerfContext::new(&mini(), PerfParams::default()).unwrap()
}

fn flat_ctx() -> PerfContext {
    let params = PerfParams {
        hierarchical: false,
        ..PerfParams::default()
    };
    PerfContext::new(&mini(), params).unwrap()
}

fn shape(tp: u32, pp: u32, dp: u32, ep: u32, cp: u32) -> ParallelismShape {
    ParallelismShape::new(tp, pp, dp, ep, cp).unwrap()
}

fn dim(time_ns: u64, worst_tier: Tier, bottleneck_mbps: u64) -> DimCost {
    DimCost {
        time_ns,
        worst_tier,
        bottleneck_mbps,
    }
}

fn group(dim: ParallelDim, index: u32) -> GroupRef {
    GroupRef { dim, index }
}

/// tp = 2, pp = 2, dp = 2 on GPUs 0–7, rank r on GPU r.
///
/// Rank r = tp_i + 2·(dp_i + 2·pp_i), so:
/// * tensor groups {0,1} {2,3} {4,5} {6,7};
/// * data groups {0,2} {1,3} {4,6} {5,7};
/// * pipeline pairs 0–4, 1–5, 2–6, 3–7.
fn three_d() -> StepEstimate {
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, 64 * MIB),
        (ParallelDim::Data, Collective::AllReduce, 256 * MIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 32 * MIB),
    ]);
    estimate(
        &ctx(),
        &shape(2, 2, 2, 1, 1),
        &comm,
        &gpus(&[0, 1, 2, 3, 4, 5, 6, 7]),
    )
    .unwrap()
}

#[test]
fn three_d_job_golden() {
    let step = three_d();

    // Tensor: slowest group {2,3}, NVLink at 3 600 000. Ring of 2:
    //   2·1·1 000 + 64 MiB × 8×10⁷ / (3.6×10⁶ × 8 000)
    //   = 2 000 + 67 108 864 / 360 = 2 000 + 186 413 = 188 413.
    assert_eq!(
        step.per_dim[&ParallelDim::Tensor],
        dim(188_413, Tier::Nvlink, 3_600_000)
    );

    // Data: slowest group {5,7}, Core at 100 000. Each NVLink domain
    // holds one member, so hierarchical reduces to a ring of 2 at Core:
    //   2·7 000 + 256 MiB × 8×10⁷ / (10⁵ × 8 500)
    //   = 14 000 + 268 435 456 / 10.625 = 14 000 + 25 264 513 = 25 278 513.
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(25_278_513, Tier::Core, 100_000)
    );

    // Pipeline: slowest pair 3–7, Core at 100 000:
    //   7 000 + 32 MiB × 8×10⁷ / (10⁵ × 8 500)
    //   = 7 000 + 33 554 432 / 10.625 = 7 000 + 3 158 064 = 3 165 064.
    assert_eq!(
        step.per_dim[&ParallelDim::Pipeline],
        dim(3_165_064, Tier::Core, 100_000)
    );

    // 188 413 + 25 278 513 + 3 165 064.
    assert_eq!(step.total_ns, 28_631_990);
    assert_eq!(step.per_dim.len(), 3);

    // Data groups 2 {4,6} and 3 {5,7} cross the 20 000 bp core link;
    // every pipeline pair is Spine at 15 000 bp or Core at 20 000 bp.
    assert_eq!(
        step.oversubscribed_groups,
        [
            group(ParallelDim::Pipeline, 0),
            group(ParallelDim::Pipeline, 1),
            group(ParallelDim::Pipeline, 2),
            group(ParallelDim::Pipeline, 3),
            group(ParallelDim::Data, 2),
            group(ParallelDim::Data, 3),
        ]
    );
}

#[test]
fn single_gpu_pipeline_pair_golden() {
    // pp = 2 on GPUs 0 and 4: one Spine pair at 266 666.
    //   5 000 + 32 MiB × 8×10⁷ / (266 666 × 9 000)
    //   = 5 000 + 2 684 354 560 000 000 / 2 399 994 000 = 5 000 + 1 118 483 = 1 123 483.
    let comm = profile(&[(ParallelDim::Pipeline, Collective::PointToPoint, 32 * MIB)]);
    let step = estimate(&ctx(), &shape(1, 2, 1, 1, 1), &comm, &gpus(&[0, 4])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Pipeline],
        dim(1_123_483, Tier::Spine, 266_666)
    );
    assert_eq!(step.total_ns, 1_123_483);
}

#[test]
fn tensor_only_golden() {
    // Ring of 2 on NVLink at 7 200 000: 2 000 + 67 108 864 / 720
    //   = 2 000 + 93 206 = 95 206.
    let comm = profile(&[(ParallelDim::Tensor, Collective::AllReduce, 64 * MIB)]);
    let step = estimate(&ctx(), &shape(2, 1, 1, 1, 1), &comm, &gpus(&[0, 1])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Tensor],
        dim(95_206, Tier::Nvlink, 7_200_000)
    );
    assert_eq!(step.total_ns, 95_206);
    assert!(step.oversubscribed_groups.is_empty());
}

/// dp = 4 on GPUs 0, 1 (node 0) and 2, 3 (node 1): ring pairs 0–1
/// Nvlink, 1–2 Leaf, 2–3 Nvlink (3 600 000), 3–0 Leaf. Ring tier Leaf,
/// bottleneck 400 000. Two NVLink domains of two members each.
fn two_nodes(ctx: &PerfContext) -> StepEstimate {
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, 256 * MIB)]);
    estimate(ctx, &shape(1, 1, 4, 1, 1), &comm, &gpus(&[0, 1, 2, 3])).unwrap()
}

#[test]
fn hierarchical_all_reduce_golden() {
    // g = 2, m = 2, S = 256 MiB. NVLink stages at the smallest member
    // NVLink bandwidth, 3 600 000:
    //   reduce-scatter: 1 000 + (S/2)/360 = 1 000 + 372 827 = 373 827;
    //   all-gather: the same, 373 827.
    // Inter-domain at Leaf, 400 000, ring of 2 on S/2 = 134 217 728:
    //   2·3 000 + 134 217 728 / 45 = 6 000 + 2 982 616 = 2 988 616.
    // Total 373 827 + 2 988 616 + 373 827 = 3 736 270.
    let step = two_nodes(&ctx());
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(3_736_270, Tier::Leaf, 400_000)
    );
    assert_eq!(step.total_ns, 3_736_270);
}

#[test]
fn flat_ring_when_hierarchical_is_off_golden() {
    // Ring of 4 at Leaf, 400 000: 6·3 000 + (6·S/4)/45
    //   = 18 000 + 402 653 184 / 45 = 18 000 + 8 947 848 = 8 965 848.
    let step = two_nodes(&flat_ctx());
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(8_965_848, Tier::Leaf, 400_000)
    );
    assert_eq!(step.total_ns, 8_965_848);
}

#[test]
fn compare_bp_golden() {
    let (hier, flat) = (two_nodes(&ctx()), two_nodes(&flat_ctx()));
    // (8 965 848 − 3 736 270) × 10 000 / 3 736 270 = 13 996.9 → 13 996.
    assert_eq!(compare_bp(&hier, &flat), 13_996);
    // (3 736 270 − 8 965 848) × 10 000 / 8 965 848 = −5 832.7 → −5 832.
    assert_eq!(compare_bp(&flat, &hier), -5_832);
    assert_eq!(compare_bp(&hier, &hier), 0);
}

#[test]
fn uneven_split_falls_back_to_flat_golden() {
    // dp = 3 on GPUs 0, 1, 2: node 0 holds two, node 1 one. Ring pairs
    // 0–1 Nvlink, 1–2 Leaf, 2–0 Leaf: tier Leaf at 400 000.
    //   4·3 000 + (4·S/3)/45 = 12 000 + 1 073 741 824 / 135
    //   = 12 000 + 7 953 643 = 7 965 643.
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, 256 * MIB)]);
    let step = estimate(&ctx(), &shape(1, 1, 3, 1, 1), &comm, &gpus(&[0, 1, 2])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(7_965_643, Tier::Leaf, 400_000)
    );
}

#[test]
fn small_all_reduce_uses_a_tree_golden() {
    // dp = 4 on GPUs 0, 2, 4, 6: pairs 0–2 Leaf 400 000, 2–4 Spine
    // 266 666, 4–6 Core 200 000, 6–0 Core 200 000. One member per
    // domain: hierarchical is a single all-reduce of 4 at Core, 200 000.
    // 512 KiB is below the 1 MiB threshold, so a tree:
    //   2·⌈log2 4⌉·7 000 + 2·524 288 × 8×10⁷ / (2×10⁵ × 8 500)
    //   = 28 000 + 1 048 576 / 21.25 = 28 000 + 49 344 = 77 344.
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, 512 * 1024)]);
    let step = estimate(&ctx(), &shape(1, 1, 4, 1, 1), &comm, &gpus(&[0, 2, 4, 6])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Data],
        dim(77_344, Tier::Core, 200_000)
    );
    assert_eq!(step.oversubscribed_groups, [group(ParallelDim::Data, 0)]);
}

#[test]
fn context_all_gather_golden() {
    // cp = 4 on GPUs 0, 2, 4, 6: the same ring, Core at 200 000.
    //   3·7 000 + (3·S/4) × 8×10⁷ / (2×10⁵ × 8 500)
    //   = 21 000 + 201 326 592 / 21.25 = 21 000 + 9 474 192 = 9 495 192.
    let comm = profile(&[(ParallelDim::Context, Collective::AllGather, 256 * MIB)]);
    let step = estimate(&ctx(), &shape(1, 1, 1, 1, 4), &comm, &gpus(&[0, 2, 4, 6])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Context],
        dim(9_495_192, Tier::Core, 200_000)
    );
}

#[test]
fn expert_all_to_all_golden() {
    // dp = 4, ep = 2 on GPUs 0–3: expert groups {0,1} and {2,3}.
    // {2,3} is NVLink at 3 600 000:
    //   1·1 000 + (S/2)/360 = 1 000 + 372 827 = 373 827.
    // ({0,1} at 7 200 000 takes 1 000 + 186 413 = 187 413.)
    let comm = profile(&[(ParallelDim::Expert, Collective::AllToAll, 256 * MIB)]);
    let step = estimate(&ctx(), &shape(1, 1, 4, 2, 1), &comm, &gpus(&[0, 1, 2, 3])).unwrap();
    assert_eq!(
        step.per_dim[&ParallelDim::Expert],
        dim(373_827, Tier::Nvlink, 3_600_000)
    );
    assert_eq!(step.total_ns, 373_827);
}

#[test]
fn placement_order_matters() {
    // The same GPUs as the tensor-only case but split across nodes:
    // tensor pairs 0–2 and 1–3 are Leaf, at 400 000.
    //   2·3 000 + 67 108 864 / 45 = 6 000 + 1 491 308 = 1 497 308.
    let comm = profile(&[(ParallelDim::Tensor, Collective::AllReduce, 64 * MIB)]);
    let step = estimate(&ctx(), &shape(2, 1, 2, 1, 1), &comm, &gpus(&[0, 2, 1, 3])).unwrap();
    // Tensor groups {0,2} and {1,3}: a ring of 2 at Leaf. Each node holds
    // one member: hierarchical is a ring of 2 at Leaf on S.
    assert_eq!(
        step.per_dim[&ParallelDim::Tensor],
        dim(1_497_308, Tier::Leaf, 400_000)
    );
}

#[test]
fn dimensions_without_traffic_are_skipped() {
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, 0),
        (ParallelDim::Data, Collective::AllReduce, 64 * MIB),
        (ParallelDim::Context, Collective::AllGather, 64 * MIB),
    ]);
    // Tensor has no bytes, context has degree 1, pipeline has no entry.
    let step = estimate(&ctx(), &shape(2, 2, 1, 1, 1), &comm, &gpus(&[0, 1, 4, 5])).unwrap();
    assert!(step.per_dim.is_empty());
    assert_eq!(step.total_ns, 0);
    assert!(step.oversubscribed_groups.is_empty());
}

#[test]
fn one_gpu_costs_nothing() {
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, 64 * MIB)]);
    let step = estimate(&ctx(), &shape(1, 1, 1, 1, 1), &comm, &gpus(&[5])).unwrap();
    assert_eq!(step.total_ns, 0);
}

#[test]
fn placement_errors() {
    let ctx = ctx();
    let comm = profile(&[(ParallelDim::Data, Collective::AllReduce, MIB)]);
    let dp2 = shape(1, 1, 2, 1, 1);

    assert_eq!(estimate(&ctx, &dp2, &comm, &[]), Err(PerfError::EmptyGroup));
    assert_eq!(
        estimate(&ctx, &dp2, &comm, &gpus(&[0, 1, 2])),
        Err(PerfError::ShapeMismatch {
            expected: 2,
            got: 3
        })
    );
    assert_eq!(
        estimate(&ctx, &dp2, &comm, &gpus(&[3, 3])),
        Err(PerfError::DuplicateGpu(GpuId::new(3)))
    );
    assert!(matches!(
        estimate(&ctx, &dp2, &comm, &gpus(&[0, 99])),
        Err(PerfError::InvalidParams(m)) if m.contains("99")
    ));
    // GPU 8 is on plane 1 only.
    assert_eq!(
        estimate(&ctx, &dp2, &comm, &gpus(&[0, 8])),
        Err(PerfError::Unreachable {
            a: GpuId::new(0),
            b: GpuId::new(8)
        })
    );
}

#[test]
fn estimator_reuse_matches_fresh_estimates() {
    let ctx = ctx();
    let mut estimator = Estimator::new(&ctx);
    let comm = profile(&[
        (ParallelDim::Tensor, Collective::AllReduce, 64 * MIB),
        (ParallelDim::Data, Collective::AllReduce, 256 * MIB),
        (ParallelDim::Pipeline, Collective::PointToPoint, 32 * MIB),
    ]);
    let s = shape(2, 2, 2, 1, 1);
    let placements = [
        gpus(&[0, 1, 2, 3, 4, 5, 6, 7]),
        gpus(&[7, 6, 5, 4, 3, 2, 1, 0]),
        gpus(&[0, 2, 1, 3, 4, 6, 5, 7]),
    ];
    for _ in 0..3 {
        for ranks in &placements {
            assert_eq!(
                estimator.estimate(&s, &comm, ranks),
                estimate(&ctx, &s, &comm, ranks)
            );
        }
        // A failed call leaves the estimator usable.
        assert!(estimator
            .estimate(&s, &comm, &gpus(&[0, 0, 1, 2, 3, 4, 5, 6]))
            .is_err());
    }
    assert_eq!(
        estimator.estimate(&s, &comm, &placements[0]).unwrap(),
        three_d()
    );
}

#[test]
fn estimate_round_trips_through_json() {
    let step = three_d();
    let json = serde_json::to_string(&step).unwrap();
    assert_eq!(serde_json::from_str::<StepEstimate>(&json).unwrap(), step);
}
