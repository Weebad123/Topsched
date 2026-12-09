//! Scalable units of NVL72 racks.
//!
//! ```text
//! site ─────────────────────────── per unit and rail: spines_per_rail Spine switches;
//! │                                with several units, per rail: cores_per_rail Core switches
//! └── su{s}        × num_sus ───── per rail: leaves_per_rail Leaf switches
//!     └── rack{r}  × racks_per_su      one NVLink domain per rack
//!         └── node{t} × trays_per_rack one node per compute tray
//!             └── pcie{0,1} ────── gpus_per_tray GPUs, half on each
//! ```
//!
//! GPU `g` of every tray has one NIC on rail `g`. That NIC is cabled to
//! the leaf switch for its rail and rack: leaf `i` of a rail serves rack
//! `i`, and with fewer leaves than racks, rack `i` uses leaf
//! `i mod leaves_per_rail`. Every leaf is cabled to every spine of its
//! unit and rail. With more than one unit, every spine is cabled to every
//! core of its rail; a single unit has no core switches. Rails never meet,
//! so each rail is its own plane: a rail-`g` NIC or switch is on plane `g`.
//!
//! GPUs in one rack share NVLink and are 0 switches apart. GPUs in
//! different racks reach each other over the rails of the NICs on their
//! PCIe switches. When their PCIe switches have the same index they are 1
//! switch apart under a shared leaf, 3 in one unit and 5 across units;
//! otherwise they cannot reach each other over the fabric.

use serde::{Deserialize, Serialize};
use topsched_model::gpu::{GpuModel, GpuSpec};
use topsched_model::ids::{PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, TopologyLevel};

use super::{
    add_domain, add_root, check_gpus_per_node, check_size, invalid, nonzero, Count, FabricParams,
    Hosts,
};
use crate::builder::TopologyBuilder;
use crate::graph::Topology;
use crate::TopologyError;

const NAME: &str = "nvl72_su";

/// The number of PCIe switch domains in a compute tray.
pub const PCIE_SWITCHES_PER_TRAY: u32 = 2;

/// Parameters of the NVL72 scalable unit generator.
///
/// Defaults: 1 scalable unit of 8 racks; 18 trays of 4 GPUs per rack, so
/// 72 GPUs per rack; 8 leaves, 4 spines and 2 cores per rail; a GB200 with
/// 196 608 MiB of memory and 14 400 000 Mbps of NVLink; and the default
/// [`FabricParams`]. That is 576 GPUs behind 32 leaf and 16 spine
/// switches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Nvl72SuParams {
    /// Scalable units. At least 1.
    pub num_sus: u32,
    /// Racks, and so NVLink domains, per scalable unit. At least 1.
    pub racks_per_su: u32,
    /// Compute trays, and so nodes, per rack. At least 1.
    pub trays_per_rack: u32,
    /// GPUs per tray, half on each of the tray's two PCIe switches. Must
    /// be even and at least 2. Also the number of rails.
    pub gpus_per_tray: u32,
    /// Leaf switches per rail in each scalable unit. At least 1 and at
    /// most `racks_per_su`.
    pub leaves_per_rail: u32,
    /// Spine switches per rail in each scalable unit. At least 1.
    pub spines_per_rail: u32,
    /// Core switches per rail, shared by every scalable unit. Used, and
    /// required to be at least 1, only when `num_sus` is more than 1.
    pub cores_per_rail: u32,
    /// The specification of every GPU.
    pub gpu: GpuSpec,
    /// NIC and link settings.
    pub fabric: FabricParams,
}

impl Default for Nvl72SuParams {
    fn default() -> Self {
        Self {
            num_sus: 1,
            racks_per_su: 8,
            trays_per_rack: 18,
            gpus_per_tray: 4,
            leaves_per_rail: 8,
            spines_per_rail: 4,
            cores_per_rail: 2,
            gpu: GpuSpec::new(GpuModel::Gb200, 196_608, 14_400_000, true)
                .expect("the default GB200 specification is valid"),
            fabric: FabricParams::default(),
        }
    }
}

impl Nvl72SuParams {
    /// Whether the fabric has a core tier.
    fn has_cores(&self) -> bool {
        self.num_sus > 1
    }

    fn check(&self) -> Result<(), TopologyError> {
        nonzero(NAME, "num_sus", self.num_sus)?;
        nonzero(NAME, "racks_per_su", self.racks_per_su)?;
        nonzero(NAME, "trays_per_rack", self.trays_per_rack)?;
        check_gpus_per_node(
            NAME,
            "gpus_per_tray",
            self.gpus_per_tray,
            PCIE_SWITCHES_PER_TRAY,
        )?;
        nonzero(NAME, "leaves_per_rail", self.leaves_per_rail)?;
        if self.leaves_per_rail > self.racks_per_su {
            return Err(invalid(
                NAME,
                format!(
                    "leaves_per_rail must be at most racks_per_su ({}), since each leaf serves at least one rack, got {}",
                    self.racks_per_su, self.leaves_per_rail
                ),
            ));
        }
        nonzero(NAME, "spines_per_rail", self.spines_per_rail)?;
        if self.has_cores() && self.cores_per_rail == 0 {
            return Err(invalid(
                NAME,
                "cores_per_rail must not be zero when num_sus is more than 1",
            ));
        }
        self.fabric.check(NAME)?;

        let (sus, rails) = (Count::from(self.num_sus), Count::from(self.gpus_per_tray));
        let racks = sus * Count::from(self.racks_per_su);
        let trays = racks * Count::from(self.trays_per_rack);
        let leaves = sus * rails * Count::from(self.leaves_per_rail);
        let spines = sus * rails * Count::from(self.spines_per_rail);
        let cores_per_rail = Count::from(if self.has_cores() {
            self.cores_per_rail
        } else {
            0
        });
        let cores = rails * cores_per_rail;
        check_size(
            NAME,
            &[
                (
                    "domains",
                    Count::from(1) + sus + racks + trays * Count::from(1 + PCIE_SWITCHES_PER_TRAY),
                ),
                ("NICs", trays * rails),
                ("switches", leaves + spines + cores),
                (
                    "links",
                    trays * rails
                        + leaves * Count::from(self.spines_per_rail)
                        + spines * cores_per_rail,
                ),
            ],
        )
    }
}

/// Generates NVL72 scalable units.
///
/// # Errors
///
/// Returns [`TopologyError::InvalidParams`] if a count is zero, if
/// `gpus_per_tray` is odd, if there are more leaves per rail than racks,
/// if the fabric settings are invalid, or if the cluster would be too
/// large.
pub fn generate(params: &Nvl72SuParams) -> Result<Topology, TopologyError> {
    builder(params)?.build()
}

/// Fills a [`TopologyBuilder`] with NVL72 scalable units, without building
/// it.
///
/// # Errors
///
/// As [`generate`].
pub fn builder(params: &Nvl72SuParams) -> Result<TopologyBuilder, TopologyError> {
    params.check()?;
    let sus = params.num_sus as usize;
    let racks_per_su = params.racks_per_su as usize;
    let trays_per_rack = params.trays_per_rack as usize;
    let rails = params.gpus_per_tray as usize;
    let leaves_per_rail = params.leaves_per_rail as usize;
    let spines_per_rail = params.spines_per_rail as usize;
    let cores_per_rail = if params.has_cores() {
        params.cores_per_rail as usize
    } else {
        0
    };
    let fabric = &params.fabric;
    let mut b = TopologyBuilder::new();

    // Domains, depth-first.
    let site = add_root(&mut b);
    let mut su_domains = Vec::with_capacity(sus);
    let mut hosts = Hosts::new(PCIE_SWITCHES_PER_TRAY);
    for s in 0..sus {
        let su = add_domain(&mut b, TopologyLevel::Leaf, site, format!("su{s}"));
        su_domains.push(su);
        for r in 0..racks_per_su {
            let rack_path = format!("su{s}/rack{r}");
            let rack = add_domain(&mut b, TopologyLevel::NvlinkDomain, su, rack_path.clone());
            for t in 0..trays_per_rack {
                hosts.add(&mut b, rack, format!("{rack_path}/node{t}"));
            }
        }
    }

    // Nodes, GPUs and NICs: one NIC per GPU, on the plane of its rail.
    let nics = hosts.add_devices(
        &mut b,
        params.gpus_per_tray,
        &params.gpu,
        1,
        |rail, _| rail,
        fabric,
    );

    // Switches: every leaf, then every spine, then every core.
    let plane = |rail: usize| Some(PlaneId::new(rail as u32));
    let mut leaves: Vec<SwitchId> = Vec::with_capacity(sus * rails * leaves_per_rail);
    for &su in &su_domains {
        for g in 0..rails {
            for _ in 0..leaves_per_rail {
                leaves.push(b.add_switch(SwitchRole::Leaf, plane(g), su));
            }
        }
    }
    let mut spines: Vec<SwitchId> = Vec::with_capacity(sus * rails * spines_per_rail);
    for _ in 0..sus {
        for g in 0..rails {
            for _ in 0..spines_per_rail {
                spines.push(b.add_switch(SwitchRole::Spine, plane(g), site));
            }
        }
    }
    let mut cores: Vec<SwitchId> = Vec::with_capacity(rails * cores_per_rail);
    for g in 0..rails {
        for _ in 0..cores_per_rail {
            cores.push(b.add_switch(SwitchRole::Core, plane(g), site));
        }
    }

    // Links: NIC to leaf, leaf to spine, spine to core.
    for (i, &nic) in nics.iter().enumerate() {
        let (tray, rail) = (i / rails, i % rails);
        let rack = tray / trays_per_rack;
        let (su, rack_in_su) = (rack / racks_per_su, rack % racks_per_su);
        let leaf = leaves[(su * rails + rail) * leaves_per_rail + rack_in_su % leaves_per_rail];
        fabric.connect(&mut b, Endpoint::Nic(nic), Endpoint::Switch(leaf));
    }
    for s in 0..sus {
        for g in 0..rails {
            for i in 0..leaves_per_rail {
                for j in 0..spines_per_rail {
                    let leaf = leaves[(s * rails + g) * leaves_per_rail + i];
                    let spine = spines[(s * rails + g) * spines_per_rail + j];
                    fabric.connect(&mut b, Endpoint::Switch(leaf), Endpoint::Switch(spine));
                }
            }
        }
    }
    for s in 0..sus {
        for g in 0..rails {
            for j in 0..spines_per_rail {
                for c in 0..cores_per_rail {
                    let spine = spines[(s * rails + g) * spines_per_rail + j];
                    let core = cores[g * cores_per_rail + c];
                    fabric.connect(&mut b, Endpoint::Switch(spine), Endpoint::Switch(core));
                }
            }
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reason(params: Nvl72SuParams) -> String {
        match generate(&params).unwrap_err() {
            TopologyError::InvalidParams {
                generator: "nvl72_su",
                reason,
            } => reason,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn documented_defaults() {
        let params = Nvl72SuParams::default();
        assert_eq!((params.num_sus, params.racks_per_su), (1, 8));
        assert_eq!((params.trays_per_rack, params.gpus_per_tray), (18, 4));
        assert_eq!(
            (
                params.leaves_per_rail,
                params.spines_per_rail,
                params.cores_per_rail
            ),
            (8, 4, 2)
        );
        assert_eq!(params.gpu.model(), &GpuModel::Gb200);
        assert_eq!(params.gpu.memory_mib(), 196_608);
        assert_eq!(params.gpu.nvlink_bandwidth_mbps(), 14_400_000);
        assert_eq!(params.fabric, FabricParams::default());

        let t = generate(&params).unwrap();
        assert_eq!(
            (t.node_count(), t.gpu_count(), t.switch_count()),
            (144, 576, 48)
        );
    }

    #[test]
    fn rejects_zeros() {
        let ok = Nvl72SuParams::default;
        let cases = [
            (Nvl72SuParams { num_sus: 0, ..ok() }, "num_sus"),
            (
                Nvl72SuParams {
                    racks_per_su: 0,
                    ..ok()
                },
                "racks_per_su",
            ),
            (
                Nvl72SuParams {
                    trays_per_rack: 0,
                    ..ok()
                },
                "trays_per_rack",
            ),
            (
                Nvl72SuParams {
                    gpus_per_tray: 0,
                    ..ok()
                },
                "gpus_per_tray",
            ),
            (
                Nvl72SuParams {
                    leaves_per_rail: 0,
                    ..ok()
                },
                "leaves_per_rail",
            ),
            (
                Nvl72SuParams {
                    spines_per_rail: 0,
                    ..ok()
                },
                "spines_per_rail",
            ),
        ];
        for (params, field) in cases {
            assert_eq!(reason(params), format!("{field} must not be zero"));
        }
    }

    #[test]
    fn gpus_per_tray_must_be_even() {
        for gpus_per_tray in [1, 3, 5] {
            let params = Nvl72SuParams {
                gpus_per_tray,
                ..Nvl72SuParams::default()
            };
            assert!(reason(params).starts_with("gpus_per_tray must be a multiple of 2"));
        }
    }

    #[test]
    fn no_more_leaves_than_racks() {
        let params = Nvl72SuParams {
            racks_per_su: 4,
            leaves_per_rail: 5,
            ..Nvl72SuParams::default()
        };
        assert!(reason(params).starts_with("leaves_per_rail must be at most racks_per_su (4)"));
    }

    #[test]
    fn cores_are_needed_only_with_several_units() {
        let one = Nvl72SuParams {
            cores_per_rail: 0,
            ..Nvl72SuParams::default()
        };
        assert!(generate(&one).is_ok());
        let two = Nvl72SuParams {
            num_sus: 2,
            cores_per_rail: 0,
            ..Nvl72SuParams::default()
        };
        assert_eq!(
            reason(two),
            "cores_per_rail must not be zero when num_sus is more than 1"
        );
    }

    #[test]
    fn rejects_a_cluster_too_large_for_the_id_space() {
        let huge = Nvl72SuParams {
            num_sus: 1_000_000,
            racks_per_su: 1_000_000,
            ..Nvl72SuParams::default()
        };
        assert!(reason(huge).starts_with("the cluster is too large"));
    }
}
