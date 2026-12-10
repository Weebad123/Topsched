//! Parameter validation, serialization and least-squares fitting.

use std::collections::BTreeMap;

use topsched_model::shape::Collective;
use topsched_perfmodel::calibration::{fit, Sample, TierParams};
use topsched_perfmodel::collectives::cost;
use topsched_perfmodel::{PerfError, PerfParams, Tier};

fn sample(tier: Tier, collective: Collective, ranks: u32, bytes: u64, measured_ns: u64) -> Sample {
    Sample {
        tier,
        collective,
        ranks,
        bytes,
        measured_ns,
    }
}

fn nominal() -> BTreeMap<Tier, u64> {
    BTreeMap::from([
        (Tier::Nvlink, 7_200_000),
        (Tier::Leaf, 400_000),
        (Tier::Spine, 400_000),
        (Tier::Core, 200_000),
    ])
}

/// Defaults with every tier set to a placeholder, so a fit is visible.
fn base() -> PerfParams {
    let mut p = PerfParams::default();
    for t in Tier::ALL {
        p.tiers.insert(
            t,
            TierParams {
                alpha_ns: 1,
                efficiency_bp: 1,
            },
        );
    }
    p
}

#[test]
fn defaults_match_the_nominal_table() {
    let p = PerfParams::default();
    let got: Vec<(Tier, u64, u32)> = p
        .tiers
        .iter()
        .map(|(t, v)| (*t, v.alpha_ns, v.efficiency_bp))
        .collect();
    assert_eq!(
        got,
        [
            (Tier::Nvlink, 1_000, 8_000),
            (Tier::Leaf, 3_000, 9_000),
            (Tier::Spine, 5_000, 9_000),
            (Tier::Core, 7_000, 8_500),
        ]
    );
    assert!(p.hierarchical);
    p.validate().unwrap();
}

#[test]
fn validate_rejects_each_problem() {
    let mut missing = PerfParams::default();
    missing.tiers.remove(&Tier::Spine);
    assert!(matches!(missing.validate(), Err(PerfError::InvalidParams(m)) if m.contains("Spine")));

    for (alpha_ns, efficiency_bp) in [(0, 5_000), (1, 0), (1, 10_001)] {
        let mut p = PerfParams::default();
        p.tiers.insert(
            Tier::Core,
            TierParams {
                alpha_ns,
                efficiency_bp,
            },
        );
        assert!(p.validate().is_err(), "{alpha_ns} {efficiency_bp}");
    }

    let mut edges = PerfParams::default();
    for t in Tier::ALL {
        edges.tiers.insert(
            t,
            TierParams {
                alpha_ns: 1,
                efficiency_bp: 10_000,
            },
        );
    }
    edges.validate().unwrap();
}

#[test]
fn params_round_trip_and_deny_unknown_fields() {
    let p = PerfParams::default();
    let json = serde_json::to_string(&p).unwrap();
    assert!(
        json.contains(r#""nvlink":{"alpha_ns":1000,"efficiency_bp":8000}"#),
        "{json}"
    );
    assert_eq!(serde_json::from_str::<PerfParams>(&json).unwrap(), p);

    let extra = json.replacen('{', r#"{"surprise":1,"#, 1);
    assert!(serde_json::from_str::<PerfParams>(&extra).is_err());
    let inner = json.replace(r#""alpha_ns":1000,"#, r#""alpha_ns":1000,"x":2,"#);
    assert!(serde_json::from_str::<PerfParams>(&inner).is_err());
}

#[test]
fn fit_recovers_point_to_point_exactly() {
    // Leaf: α = 3 000, e = 9 000 at 400 000 Mbps, so S bytes take S/45 ns.
    let samples = [
        sample(Tier::Leaf, Collective::PointToPoint, 2, 450_000, 13_000),
        sample(
            Tier::Leaf,
            Collective::PointToPoint,
            2,
            45_000_000,
            1_003_000,
        ),
        sample(
            Tier::Leaf,
            Collective::PointToPoint,
            2,
            90_000_000,
            2_003_000,
        ),
    ];
    let fitted = fit(&samples, &base(), &nominal()).unwrap();
    assert_eq!(
        fitted.tiers[&Tier::Leaf],
        TierParams {
            alpha_ns: 3_000,
            efficiency_bp: 9_000
        }
    );
    // Tiers without samples keep their base values.
    assert_eq!(fitted.tiers[&Tier::Nvlink], base().tiers[&Tier::Nvlink]);
}

#[test]
fn fit_normalises_by_the_ranks_factor() {
    // Spine ring all-reduce on 8 ranks, α = 5 000, e = 9 000, 400 000 Mbps:
    // t = 14·5 000 + (14·S/8)/45.
    //   S = 360 000 000: 70 000 + 14 000 000 = 14 070 000.
    //   S = 720 000 000: 70 000 + 28 000 000 = 28 070 000.
    // Core all-gather and all-to-all on 4 ranks, α = 7 000, e = 8 500,
    // 200 000 Mbps, so S bytes take 4·S/85 ns:
    // t = 3·7 000 + (3·S/4)·4/85 = 21 000 + 3·S/85.
    //   S =  85 000 000: 21 000 + 3 000 000 = 3 021 000.
    //   S = 170 000 000: 21 000 + 6 000 000 = 6 021 000.
    let samples = [
        sample(
            Tier::Spine,
            Collective::AllReduce,
            8,
            360_000_000,
            14_070_000,
        ),
        sample(
            Tier::Spine,
            Collective::AllReduce,
            8,
            720_000_000,
            28_070_000,
        ),
        sample(Tier::Core, Collective::AllGather, 4, 85_000_000, 3_021_000),
        sample(Tier::Core, Collective::AllToAll, 4, 170_000_000, 6_021_000),
    ];
    let fitted = fit(&samples, &base(), &nominal()).unwrap();
    assert_eq!(
        fitted.tiers[&Tier::Spine],
        TierParams {
            alpha_ns: 5_000,
            efficiency_bp: 9_000
        }
    );
    assert_eq!(
        fitted.tiers[&Tier::Core],
        TierParams {
            alpha_ns: 7_000,
            efficiency_bp: 8_500
        }
    );
}

#[test]
fn fit_recovers_the_model_from_its_own_costs() {
    // Samples priced by the model itself carry its rounding; the fit lands
    // within a nanosecond and a basis point.
    let truth = TierParams {
        alpha_ns: 4_321,
        efficiency_bp: 7_777,
    };
    let samples: Vec<Sample> = [(8, 1 << 24), (8, 1 << 26), (16, 1 << 28), (32, 1 << 30)]
        .into_iter()
        .map(|(n, s)| {
            let t = cost(Collective::AllGather, n, s, &truth, 400_000);
            sample(Tier::Leaf, Collective::AllGather, n, s, t)
        })
        .collect();
    let fitted = fit(&samples, &base(), &nominal()).unwrap().tiers[&Tier::Leaf];
    assert!(fitted.alpha_ns.abs_diff(truth.alpha_ns) <= 1, "{fitted:?}");
    assert!(
        fitted.efficiency_bp.abs_diff(truth.efficiency_bp) <= 1,
        "{fitted:?}"
    );
}

#[test]
fn fit_skips_tiers_without_two_distinct_sizes() {
    let samples = [
        sample(Tier::Leaf, Collective::PointToPoint, 2, 1_000, 5_000),
        sample(Tier::Spine, Collective::PointToPoint, 2, 1_000, 5_000),
        sample(Tier::Spine, Collective::PointToPoint, 2, 1_000, 6_000),
    ];
    assert_eq!(fit(&samples, &base(), &nominal()).unwrap(), base());
}

#[test]
fn fit_clamps_to_valid_ranges() {
    // Time falls with size: negative slope → full efficiency; the
    // intercept is positive.
    let falling = [
        sample(Tier::Leaf, Collective::PointToPoint, 2, 1_000, 9_000),
        sample(Tier::Leaf, Collective::PointToPoint, 2, 2_000, 8_000),
    ];
    let p = fit(&falling, &base(), &nominal()).unwrap().tiers[&Tier::Leaf];
    assert_eq!(p.efficiency_bp, 10_000);
    assert_eq!(p.alpha_ns, 10_000);

    // A line through below the origin: α clamps to 1. Absurdly slow
    // transfers: efficiency clamps to 1.
    let steep = [
        sample(Tier::Leaf, Collective::PointToPoint, 2, 1_000, 1_000_000),
        sample(Tier::Leaf, Collective::PointToPoint, 2, 2_000, 3_000_000),
    ];
    let p = fit(&steep, &base(), &nominal()).unwrap().tiers[&Tier::Leaf];
    assert_eq!(p.alpha_ns, 1);
    assert_eq!(p.efficiency_bp, 1);
    fit(&steep, &base(), &nominal())
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn fit_refuses_bad_input() {
    let one_rank = [sample(Tier::Leaf, Collective::AllReduce, 1, 1_000, 1_000)];
    assert!(matches!(
        fit(&one_rank, &base(), &nominal()),
        Err(PerfError::InvalidParams(_))
    ));

    let two = [
        sample(Tier::Core, Collective::PointToPoint, 2, 1_000, 1_000),
        sample(Tier::Core, Collective::PointToPoint, 2, 2_000, 2_000),
    ];
    let mut no_core = nominal();
    no_core.remove(&Tier::Core);
    assert!(matches!(
        fit(&two, &base(), &no_core),
        Err(PerfError::InvalidParams(m)) if m.contains("Core")
    ));

    let mut bad_base = base();
    bad_base.tiers.remove(&Tier::Leaf);
    assert!(fit(&two, &bad_base, &nominal()).is_err());
}

#[test]
fn fit_reports_overflow() {
    let huge = [
        // x² alone exceeds i128 for x near u64::MAX.
        sample(Tier::Leaf, Collective::PointToPoint, 2, u64::MAX, u64::MAX),
        sample(Tier::Leaf, Collective::PointToPoint, 2, u64::MAX / 2, 1),
    ];
    assert!(matches!(
        fit(&huge, &base(), &nominal()),
        Err(PerfError::Overflow(_))
    ));
}
