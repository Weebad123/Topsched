//! Shape planner golden cases: every field of every plan, checked against
//! values worked out by hand from the cluster's layout.
//!
//! See `common::Mini` for the hand-built cluster and its table of
//! acceptable-GPU counts per level, which the scope levels below are read
//! off. The generated clusters are:
//!
//! * the default HGX SuperPOD: 1 unit (Leaf level) of 32 nodes × 8 H100s
//!   on 4 PCIe switches, each node its own NVLink domain; largest domain
//!   per level: PcieSwitch 2, Node 8, NvlinkDomain 8, Leaf 256, Site 256;
//! * the default NVL72 unit: 8 racks (NvlinkDomain level) of 18 trays × 4
//!   GB200s on 2 PCIe switches; largest domain per level: PcieSwitch 2,
//!   Node 4, NvlinkDomain 72, Leaf 576, Site 576.

mod common;

use common::{any_h100, mini, profile, shape, training_request, Rules, GIB, MIB};
use topsched_model::constraints::{Constraints, GpuSelector};
use topsched_model::gpu::{GpuModel, GpuSlice, MigProfile};
use topsched_model::reasons::ReasonCode;
use topsched_model::shape::{Collective, CommProfile, ParallelDim, ParallelismShape};
use topsched_model::topology::TopologyLevel::{
    self, Leaf, Node, NvlinkDomain, PcieSwitch, Site, SpineGroup,
};
use topsched_placement::shape_planner::plan;
use topsched_placement::{PlacementConfig, PlacementPlan};
use topsched_topology::generators::{hgx_superpod, nvl72_su, HgxSuperpodParams, Nvl72SuParams};
use topsched_topology::Topology;

use ParallelDim::{Context, Data, Expert, Pipeline, Tensor};

fn config() -> PlacementConfig {
    PlacementConfig::default()
}

fn up_to(level: TopologyLevel) -> PlacementConfig {
    PlacementConfig {
        max_scope_level: level,
        ..PlacementConfig::default()
    }
}

/// Plans a training job on H100s.
fn h100_plan(
    topology: &Topology,
    s: ParallelismShape,
    comm: Option<CommProfile>,
) -> Result<PlacementPlan, ReasonCode> {
    plan(topology, &training_request(s, comm, any_h100()), &config())
}

#[allow(clippy::too_many_arguments)]
fn expected(
    total_gpus: u32,
    required_group: u32,
    preferred_group: u32,
    group_count: u32,
    rail_aligned: bool,
    cut_order: &[ParallelDim],
    scope_levels: &[TopologyLevel],
) -> PlacementPlan {
    PlacementPlan {
        total_gpus,
        required_group,
        preferred_group,
        group_count,
        rail_aligned,
        cut_order: cut_order.to_vec(),
        scope_levels: scope_levels.to_vec(),
    }
}

#[test]
fn golden_single_gpu() {
    // One H100 fits a domain at every level. Nothing to cut or align.
    let m = mini();
    assert_eq!(
        h100_plan(&m.topology, shape(1, 1, 1, 1, 1), None),
        Ok(expected(
            1,
            1,
            1,
            1,
            false,
            &[],
            &[PcieSwitch, Node, NvlinkDomain, Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_one_node_tensor_group() {
    // tp = 4: one group of 4. A PCIe switch has 2 H100s, a node has 4.
    let m = mini();
    let comm = profile(&[(Tensor, Collective::AllReduce, 64 * MIB)]);
    assert_eq!(
        h100_plan(&m.topology, shape(4, 1, 1, 1, 1), Some(comm)),
        Ok(expected(
            4,
            4,
            4,
            1,
            false,
            &[],
            &[Node, NvlinkDomain, Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_two_nodes_data_parallel() {
    // tp = 4, dp = 2: 8 GPUs in 2 groups of 4. Data moves bytes, so the
    // job is rail aligned and Data is the one dimension to cut. Only rg0
    // (8 H100s), pod0 (12) and the site (16) hold 8.
    let m = mini();
    let comm = profile(&[
        (Tensor, Collective::AllReduce, 64 * MIB),
        (Data, Collective::AllReduce, 256 * MIB),
    ]);
    assert_eq!(
        h100_plan(&m.topology, shape(4, 1, 2, 1, 1), Some(comm)),
        Ok(expected(
            8,
            4,
            4,
            2,
            true,
            &[Data],
            &[Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_four_dimensions_cut_cheapest_first() {
    // tp = 2, pp = 2, dp = 2, cp = 2: 16 GPUs, 8 groups of 2, preferred
    // groups of tp × cp = 4. Pipeline sends 32 MiB and Data 256 MiB, so
    // Pipeline is cut first; Context goes last however little it sends.
    // Only the site has 16 H100s.
    let m = mini();
    let comm = profile(&[
        (Tensor, Collective::AllReduce, 64 * MIB),
        (Pipeline, Collective::PointToPoint, 32 * MIB),
        (Data, Collective::AllReduce, 256 * MIB),
        (Context, Collective::AllGather, MIB),
    ]);
    assert_eq!(
        h100_plan(&m.topology, shape(2, 2, 2, 1, 2), Some(comm)),
        Ok(expected(
            16,
            2,
            4,
            8,
            true,
            &[Pipeline, Data, Context],
            &[Site]
        ))
    );
}

#[test]
fn golden_cut_order_follows_bytes_not_declaration_order() {
    // Data sends less than Pipeline here, so Data is cut first.
    let m = mini();
    let comm = profile(&[
        (Pipeline, Collective::PointToPoint, GIB),
        (Data, Collective::AllReduce, MIB),
    ]);
    assert_eq!(
        h100_plan(&m.topology, shape(2, 2, 2, 1, 1), Some(comm)),
        Ok(expected(
            8,
            2,
            2,
            4,
            true,
            &[Data, Pipeline],
            &[Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_expert_parallelism_and_ties() {
    // dp = 4 with ep = 2; pp = 1 so Pipeline is not cut at all. Expert
    // sends 8 MiB, Data 64 MiB: Expert first.
    let m = mini();
    let sized = profile(&[
        (Data, Collective::AllReduce, 64 * MIB),
        (Expert, Collective::AllToAll, 8 * MIB),
    ]);
    assert_eq!(
        h100_plan(&m.topology, shape(2, 1, 4, 2, 1), Some(sized)),
        Ok(expected(
            8,
            2,
            2,
            4,
            true,
            &[Expert, Data],
            &[Leaf, SpineGroup, Site]
        ))
    );

    // Equal sizes keep the order Pipeline, Data, Expert.
    let tied = profile(&[
        (Pipeline, Collective::PointToPoint, MIB),
        (Data, Collective::AllReduce, MIB),
        (Expert, Collective::AllToAll, MIB),
    ]);
    assert_eq!(
        h100_plan(&m.topology, shape(1, 2, 4, 2, 1), Some(tied)),
        Ok(expected(
            8,
            1,
            1,
            8,
            true,
            &[Pipeline, Data, Expert],
            &[Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_default_profile_moves_no_bytes() {
    // The default profile has zero bytes everywhere: not rail aligned,
    // and the cut order falls back to Pipeline, Data.
    let m = mini();
    assert_eq!(
        h100_plan(&m.topology, shape(2, 2, 3, 1, 1), None),
        Ok(expected(
            12,
            2,
            2,
            6,
            false,
            &[Pipeline, Data],
            &[SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_data_bytes_without_data_parallelism() {
    // A Data entry with bytes but dp = 1: nothing to align.
    let m = mini();
    let comm = profile(&[(Data, Collective::AllReduce, GIB)]);
    assert_eq!(
        h100_plan(&m.topology, shape(2, 2, 1, 1, 1), Some(comm)),
        Ok(expected(
            4,
            2,
            2,
            2,
            false,
            &[Pipeline],
            &[Node, NvlinkDomain, Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_context_only() {
    // tp = 2, cp = 2: one preferred group of 4, two required groups.
    let m = mini();
    let comm = profile(&[(Context, Collective::AllGather, GIB)]);
    assert_eq!(
        h100_plan(&m.topology, shape(2, 1, 1, 1, 2), Some(comm)),
        Ok(expected(
            4,
            2,
            4,
            2,
            false,
            &[Context],
            &[Node, NvlinkDomain, Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_other_model_counts_only_its_own_gpus() {
    // The 4 B200s are all on node 3; every level from Node up holds them.
    let m = mini();
    let b200 = Constraints::for_gpu(GpuSelector::Model(GpuModel::B200));
    let request = training_request(shape(2, 1, 2, 1, 1), None, b200.clone());
    assert_eq!(
        plan(&m.topology, &request, &config()),
        Ok(expected(
            4,
            2,
            2,
            2,
            false,
            &[Data],
            &[Node, NvlinkDomain, Leaf, SpineGroup, Site]
        ))
    );
    // A fifth B200 does not exist.
    let five = training_request(shape(1, 1, 5, 1, 1), None, b200);
    assert_eq!(
        plan(&m.topology, &five, &config()),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn golden_memory_selector_spans_models() {
    // Every GPU has at least 80 000 MiB: 20 acceptable GPUs, 8 of them
    // in rg2 as well as rg0.
    let m = mini();
    let any = Constraints::for_gpu(GpuSelector::MinMemory { mib: 80_000 });
    let twenty = training_request(shape(4, 1, 5, 1, 1), None, any.clone());
    assert_eq!(
        plan(&m.topology, &twenty, &config()),
        Ok(expected(20, 4, 4, 5, false, &[Data], &[Site]))
    );
    // Only the B200s have 100 000 MiB.
    let big = Constraints::for_gpu(GpuSelector::MinMemory { mib: 100_000 });
    let eight = training_request(shape(4, 1, 2, 1, 1), None, big);
    assert_eq!(
        plan(&m.topology, &eight, &config()),
        Err(ReasonCode::InsufficientCapacity)
    );
    // AnyOf with both models is the same 20.
    let either = Constraints::for_gpu(GpuSelector::AnyOf(
        [GpuModel::H100Sxm, GpuModel::B200].into(),
    ));
    let twenty = training_request(shape(4, 1, 5, 1, 1), None, either);
    assert_eq!(
        plan(&m.topology, &twenty, &config()).unwrap().scope_levels,
        [Site]
    );
}

#[test]
fn golden_mig_slice_needs_a_capable_gpu() {
    // The fixture's B200s are not MIG capable, so a MIG slice on "any
    // GPU with 80 000 MiB" can use the 16 H100s only.
    let m = mini();
    let slice = GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 9_728).unwrap());
    let constraints = Constraints::new(
        GpuSelector::MinMemory { mib: 80_000 },
        slice,
        vec![],
        vec![],
        None,
        Default::default(),
        None,
        None,
    );
    let sixteen = training_request(shape(1, 1, 16, 1, 1), None, constraints.clone());
    assert_eq!(
        plan(&m.topology, &sixteen, &config()),
        Ok(expected(16, 1, 1, 16, false, &[Data], &[Site]))
    );
    let seventeen = training_request(shape(1, 1, 17, 1, 1), None, constraints);
    assert_eq!(
        plan(&m.topology, &seventeen, &config()),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn golden_no_nvlink_domain_fits() {
    // tp = 8 on nodes of 4: 8 H100s exist (16 do), but no NVLink domain
    // has 8.
    let m = mini();
    assert_eq!(
        h100_plan(&m.topology, shape(8, 1, 1, 1, 1), None),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
    assert_eq!(
        h100_plan(&m.topology, shape(5, 1, 2, 1, 1), None),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
    // tp = 4 is the largest that fits.
    assert!(h100_plan(&m.topology, shape(4, 1, 4, 1, 1), None).is_ok());
}

#[test]
fn golden_insufficient_capacity() {
    // 16 H100s exist; 17 do not.
    let m = mini();
    assert_eq!(
        h100_plan(&m.topology, shape(1, 1, 16, 1, 1), None),
        Ok(expected(16, 1, 1, 16, false, &[Data], &[Site]))
    );
    assert_eq!(
        h100_plan(&m.topology, shape(1, 1, 17, 1, 1), None),
        Err(ReasonCode::InsufficientCapacity)
    );
    // Too large for the cluster and for every NVLink domain: capacity is
    // checked first.
    assert_eq!(
        h100_plan(&m.topology, shape(8, 1, 4, 1, 1), None),
        Err(ReasonCode::InsufficientCapacity)
    );
    // A model the cluster does not have at all.
    let h200 = Constraints::for_gpu(GpuSelector::Model(GpuModel::H200Sxm));
    assert_eq!(
        plan(
            &m.topology,
            &training_request(shape(1, 1, 1, 1, 1), None, h200),
            &config()
        ),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn golden_max_scope_level_cuts_off_wider_levels() {
    let m = mini();
    let eight = training_request(shape(4, 1, 2, 1, 1), None, any_h100());
    // 8 H100s: Leaf, SpineGroup and Site hold them.
    assert_eq!(
        plan(&m.topology, &eight, &up_to(SpineGroup))
            .unwrap()
            .scope_levels,
        [Leaf, SpineGroup]
    );
    assert_eq!(
        plan(&m.topology, &eight, &up_to(Leaf))
            .unwrap()
            .scope_levels,
        [Leaf]
    );
    // No NVLink domain holds 8, so nothing is left below Leaf.
    assert_eq!(
        plan(&m.topology, &eight, &up_to(NvlinkDomain)),
        Err(ReasonCode::InsufficientCapacity)
    );
    // 12 H100s need pod0; capped at Leaf there is nowhere.
    let twelve = training_request(shape(4, 1, 3, 1, 1), None, any_h100());
    assert_eq!(
        plan(&m.topology, &twelve, &up_to(SpineGroup))
            .unwrap()
            .scope_levels,
        [SpineGroup]
    );
    assert_eq!(
        plan(&m.topology, &twelve, &up_to(Leaf)),
        Err(ReasonCode::InsufficientCapacity)
    );
    // The cap does not change anything else about the plan.
    let capped = plan(&m.topology, &eight, &up_to(Leaf)).unwrap();
    let open = plan(&m.topology, &eight, &config()).unwrap();
    assert_eq!(
        PlacementPlan {
            scope_levels: open.scope_levels.clone(),
            ..capped
        },
        open
    );
}

#[test]
fn golden_plan_ignores_occupancy_constraints_and_spares() {
    // The plan is about hardware that exists. Domain and plane
    // constraints are the filters' business, and spares are not counted.
    let m = mini();
    let pinned = Rules {
        require: vec![common::by_id(m.leaves[1])],
        plane: Some(topsched_model::ids::PlaneId::new(1)),
        ..Rules::default()
    }
    .h100();
    let mut request = training_request(shape(4, 1, 2, 1, 1), None, pinned);
    request.spares = 100;
    assert_eq!(
        plan(&m.topology, &request, &config()),
        Ok(expected(
            8,
            4,
            4,
            2,
            false,
            &[Data],
            &[Leaf, SpineGroup, Site]
        ))
    );
}

#[test]
fn golden_hgx_superpod() {
    let topology = hgx_superpod::generate(&HgxSuperpodParams::default()).unwrap();
    let comm = |data: u64| {
        Some(profile(&[
            (Tensor, Collective::AllReduce, GIB),
            (Data, Collective::AllReduce, data),
        ]))
    };
    // One node's worth: 8 H100s. A PCIe switch has 2.
    assert_eq!(
        h100_plan(&topology, shape(8, 1, 1, 1, 1), comm(GIB)),
        Ok(expected(
            8,
            8,
            8,
            1,
            false,
            &[],
            &[Node, NvlinkDomain, Leaf, Site]
        ))
    );
    // Eight nodes: only the unit (Leaf level) and the site hold 64.
    assert_eq!(
        h100_plan(&topology, shape(8, 1, 8, 1, 1), comm(GIB)),
        Ok(expected(64, 8, 8, 8, true, &[Data], &[Leaf, Site]))
    );
    // The whole pod, as 2-GPU tensor groups with context parallelism.
    assert_eq!(
        h100_plan(&topology, shape(2, 1, 32, 1, 4), comm(0)),
        Ok(expected(
            256,
            2,
            8,
            128,
            false,
            &[Data, Context],
            &[Leaf, Site]
        ))
    );
    // One more GPU than the pod has, and a tensor group wider than a node.
    assert_eq!(
        h100_plan(&topology, shape(1, 1, 257, 1, 1), None),
        Err(ReasonCode::InsufficientCapacity)
    );
    assert_eq!(
        h100_plan(&topology, shape(16, 1, 2, 1, 1), None),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
}

#[test]
fn golden_nvl72_rack() {
    let topology = nvl72_su::generate(&Nvl72SuParams::default()).unwrap();
    let gb200 = || Constraints::for_gpu(GpuSelector::Model(GpuModel::Gb200));
    let on = |s: ParallelismShape| plan(&topology, &training_request(s, None, gb200()), &config());
    // A whole rack is one NVLink domain of 72: tp = 72 fits, and a node
    // (4 GPUs) does not hold it.
    assert_eq!(
        on(shape(72, 1, 1, 1, 1)),
        Ok(expected(
            72,
            72,
            72,
            1,
            false,
            &[],
            &[NvlinkDomain, Leaf, Site]
        ))
    );
    assert_eq!(
        on(shape(73, 1, 1, 1, 1)),
        Err(ReasonCode::NoNvlinkDomainFits)
    );
    // Four GPUs fit a tray.
    assert_eq!(
        on(shape(4, 1, 1, 1, 1)),
        Ok(expected(
            4,
            4,
            4,
            1,
            false,
            &[],
            &[Node, NvlinkDomain, Leaf, Site]
        ))
    );
    // All 576, as 8 racks' worth of 36-GPU tensor groups.
    assert_eq!(
        on(shape(36, 1, 16, 1, 1)),
        Ok(expected(576, 36, 36, 16, false, &[Data], &[Leaf, Site]))
    );
    // H100s do not exist here.
    assert_eq!(
        h100_plan(&topology, shape(1, 1, 1, 1, 1), None),
        Err(ReasonCode::InsufficientCapacity)
    );
}

#[test]
fn plans_round_trip_through_json() {
    let m = mini();
    let p = h100_plan(&m.topology, shape(2, 2, 2, 1, 1), None).unwrap();
    let json = serde_json::to_string(&p).unwrap();
    assert_eq!(serde_json::from_str::<PlacementPlan>(&json).unwrap(), p);
}
