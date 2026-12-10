//! How fast two GPUs can talk.
//!
//! [`PerfContext::path`] classifies the path between two GPUs into a
//! [`Tier`] by its switch hop count and gives the per-GPU bandwidth at its
//! bottleneck, as a [`PathClass`].
//!
//! # Hops and tiers
//!
//! Hops are counted as [`Topology::network_hops`] counts them: 0 inside
//! one NVLink domain, otherwise one plus the switch-to-switch distance
//! between the two NICs' leaf switches, minimised over every pair of one
//! NIC of each GPU on the same plane.
//!
//! | Hops | Tier |
//! | --- | --- |
//! | 0 | [`Tier::Nvlink`] |
//! | 1 | [`Tier::Leaf`] |
//! | 2–3 | [`Tier::Spine`] |
//! | 4 or more | [`Tier::Core`] |
//!
//! # Bottleneck bandwidth
//!
//! * **Nvlink** — the smaller of the two GPUs' NVLink bandwidths.
//! * **Leaf** — the smaller of the two GPUs' NIC bandwidths on the plane
//!   used, taking each GPU's fastest NIC on that plane.
//! * **Spine** — the Leaf figure × 10 000 / `w`, where `w` is the worst
//!   (largest) `oversubscription_bp` over the switch-to-switch links that
//!   touch either NIC's leaf switch.
//! * **Core** — as Spine, but `w` also covers every switch-to-switch link
//!   touching a Spine-role switch that either leaf links to.
//!
//! A link with no oversubscription counts as 10 000, and so does a leaf
//! with no uplinks. When several NIC pairs reach the minimum hop count, the
//! one with the most bandwidth is used. Divisions round down.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use topsched_model::ids::{GpuId, PlaneId, SwitchId};
use topsched_model::topology::{Endpoint, SwitchRole, NO_OVERSUBSCRIPTION_BP};
use topsched_topology::Topology;

use crate::calibration::{PerfParams, TierParams};
use crate::PerfError;

/// A class of path between two GPUs, ordered from fastest to slowest:
/// `Nvlink < Leaf < Spine < Core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Tier {
    /// Inside one NVLink domain: 0 hops.
    Nvlink,
    /// Under one leaf switch: 1 hop.
    Leaf,
    /// Through the spine layer: 2 or 3 hops.
    Spine,
    /// Through the core layer: 4 or more hops.
    Core,
}

impl Tier {
    /// Every tier, from fastest to slowest.
    pub const ALL: [Self; 4] = [Self::Nvlink, Self::Leaf, Self::Spine, Self::Core];

    /// The tier of a path `hops` switches long.
    #[must_use]
    pub const fn from_hops(hops: u8) -> Self {
        match hops {
            0 => Self::Nvlink,
            1 => Self::Leaf,
            2 | 3 => Self::Spine,
            _ => Self::Core,
        }
    }
}

/// The class and bottleneck of the path between two GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PathClass {
    /// The tier the hop count falls in.
    pub tier: Tier,
    /// Fabric switches on the path; 0 inside an NVLink domain.
    pub hops: u8,
    /// Per-GPU bandwidth at the bottleneck, in megabits per second.
    pub bandwidth_mbps: u64,
    /// The worst oversubscription applied to the path, in basis points.
    /// 10 000 (1:1) for Nvlink and Leaf paths.
    pub oversubscription_bp: u32,
}

impl PathClass {
    /// Whether oversubscription cuts this path's bandwidth: a Spine or
    /// Core path through a link worse than 1:1.
    #[must_use]
    pub fn is_oversubscribed(&self) -> bool {
        self.tier >= Tier::Spine && self.oversubscription_bp > NO_OVERSUBSCRIPTION_BP
    }
}

/// One NIC of a GPU that reaches a leaf switch.
#[derive(Clone, Copy, Debug)]
struct NicEntry {
    plane: PlaneId,
    /// The NIC's leaf switch, as a raw switch ID.
    leaf: u32,
    /// The bandwidth of the GPU's fastest NIC on `plane`.
    plane_best_mbps: u64,
}

/// A topology with everything [`path`](Self::path) needs precomputed, and
/// the parameters estimates are made with.
#[derive(Clone, Debug)]
pub struct PerfContext {
    topology: Arc<Topology>,
    params: PerfParams,
    /// Per GPU: its NVLink bandwidth.
    nvlink_mbps: Vec<u64>,
    /// Per GPU: its NVLink domain, as a raw domain ID.
    nvlink_domain: Vec<u32>,
    /// Per GPU: `nics[nic_start[g]..nic_start[g + 1]]` are its NICs that
    /// reach a leaf, in [`Topology::nics_of`] order.
    nic_start: Vec<u32>,
    nics: Vec<NicEntry>,
    /// Per switch: for a leaf, the worst oversubscription of its uplinks.
    spine_bp: Vec<u32>,
    /// Per switch: for a leaf, the worst oversubscription of its uplinks
    /// and of its spines' links.
    core_bp: Vec<u32>,
}

impl PerfContext {
    /// Precomputes path data for `topology`, keeping a copy of it.
    ///
    /// # Errors
    ///
    /// Returns [`PerfError::InvalidParams`] if `params` fails
    /// [`PerfParams::validate`].
    pub fn new(topology: &Topology, params: PerfParams) -> Result<Self, PerfError> {
        Self::from_arc(Arc::new(topology.clone()), params)
    }

    /// As [`new`](Self::new), sharing an existing `Arc` instead of copying.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn from_arc(topology: Arc<Topology>, params: PerfParams) -> Result<Self, PerfError> {
        params.validate()?;
        let (spine_bp, core_bp) = oversubscription(&topology);
        let leaf_of = nic_leaves(&topology);

        let gpu_count = topology.gpu_count();
        let mut nvlink_mbps = Vec::with_capacity(gpu_count);
        let mut nvlink_domain = Vec::with_capacity(gpu_count);
        let mut nic_start = Vec::with_capacity(gpu_count + 1);
        let mut nics = Vec::new();
        nic_start.push(0);
        for gpu in topology.gpus() {
            nvlink_mbps.push(gpu.spec.nvlink_bandwidth_mbps());
            nvlink_domain.push(gpu.nvlink_domain.get());
            let first = nics.len();
            for &nic_id in topology.nics_of(gpu.id) {
                let Some(leaf) = leaf_of[nic_id.get() as usize] else {
                    continue;
                };
                let nic = topology
                    .nic(nic_id)
                    .expect("nics_of lists this topology's NICs");
                nics.push(NicEntry {
                    plane: nic.plane(),
                    leaf,
                    plane_best_mbps: nic.bandwidth_mbps(),
                });
            }
            // Give every entry its plane's best bandwidth.
            let own = &mut nics[first..];
            for i in 0..own.len() {
                let best = own
                    .iter()
                    .filter(|other| other.plane == own[i].plane)
                    .map(|other| other.plane_best_mbps)
                    .max()
                    .unwrap_or(0);
                own[i].plane_best_mbps = best;
            }
            nic_start
                .push(u32::try_from(nics.len()).map_err(|_| PerfError::Overflow("NIC count"))?);
        }

        Ok(Self {
            topology,
            params,
            nvlink_mbps,
            nvlink_domain,
            nic_start,
            nics,
            spine_bp,
            core_bp,
        })
    }

    /// The topology this context describes.
    #[must_use]
    pub fn topology(&self) -> &Arc<Topology> {
        &self.topology
    }

    /// The parameters estimates are made with.
    #[must_use]
    pub fn params(&self) -> &PerfParams {
        &self.params
    }

    /// The parameters of `tier`.
    #[must_use]
    pub fn tier_params(&self, tier: Tier) -> &TierParams {
        self.params.tier(tier)
    }

    /// The number of GPUs in the topology.
    #[must_use]
    pub fn gpu_count(&self) -> usize {
        self.nvlink_mbps.len()
    }

    /// The NVLink bandwidth of `gpu`, or `None` if the topology has no
    /// such GPU.
    #[must_use]
    pub fn nvlink_bandwidth(&self, gpu: GpuId) -> Option<u64> {
        self.nvlink_mbps.get(gpu.get() as usize).copied()
    }

    /// The NVLink domain of `gpu`, as a raw domain ID. Panics on a foreign
    /// GPU; callers check first.
    pub(crate) fn nvlink_domain_raw(&self, gpu: GpuId) -> u32 {
        self.nvlink_domain[gpu.get() as usize]
    }

    /// Classifies the path between `a` and `b`. Does not allocate.
    ///
    /// `path(a, a)` is an Nvlink path with the GPU's own NVLink bandwidth.
    ///
    /// # Errors
    ///
    /// Returns [`PerfError::Unreachable`] if the GPUs share no NVLink
    /// domain and no connected plane, or if either is not in the topology.
    pub fn path(&self, a: GpuId, b: GpuId) -> Result<PathClass, PerfError> {
        let unreachable = PerfError::Unreachable { a, b };
        let (ia, ib) = (a.get() as usize, b.get() as usize);
        let (Some(&domain_a), Some(&domain_b)) =
            (self.nvlink_domain.get(ia), self.nvlink_domain.get(ib))
        else {
            return Err(unreachable);
        };
        if domain_a == domain_b {
            return Ok(PathClass {
                tier: Tier::Nvlink,
                hops: 0,
                bandwidth_mbps: self.nvlink_mbps[ia].min(self.nvlink_mbps[ib]),
                oversubscription_bp: NO_OVERSUBSCRIPTION_BP,
            });
        }

        // (hops, bandwidth, oversubscription) of the best NIC pair so far.
        let mut best: Option<(u8, u64, u32)> = None;
        for nic_a in self.nics_of(ia) {
            for nic_b in self.nics_of(ib) {
                if nic_a.plane != nic_b.plane {
                    continue;
                }
                let Some(distance) = self
                    .topology
                    .leaf_distance(SwitchId::new(nic_a.leaf), SwitchId::new(nic_b.leaf))
                else {
                    continue;
                };
                // Stored distances stop at 254, so this cannot overflow.
                let hops = distance + 1;
                let nic_mbps = nic_a.plane_best_mbps.min(nic_b.plane_best_mbps);
                let over = match Tier::from_hops(hops) {
                    Tier::Nvlink | Tier::Leaf => NO_OVERSUBSCRIPTION_BP,
                    Tier::Spine => {
                        self.spine_bp[nic_a.leaf as usize].max(self.spine_bp[nic_b.leaf as usize])
                    }
                    Tier::Core => {
                        self.core_bp[nic_a.leaf as usize].max(self.core_bp[nic_b.leaf as usize])
                    }
                };
                let mbps = oversubscribed(nic_mbps, over);
                let better = match best {
                    None => true,
                    Some((h, m, _)) => hops < h || (hops == h && mbps > m),
                };
                if better {
                    best = Some((hops, mbps, over));
                }
            }
        }
        let (hops, bandwidth_mbps, oversubscription_bp) = best.ok_or(unreachable)?;
        Ok(PathClass {
            tier: Tier::from_hops(hops),
            hops,
            bandwidth_mbps,
            oversubscription_bp,
        })
    }

    fn nics_of(&self, gpu: usize) -> &[NicEntry] {
        let start = self.nic_start[gpu] as usize;
        let end = self.nic_start[gpu + 1] as usize;
        &self.nics[start..end]
    }
}

/// `mbps × 10 000 / over_bp`, rounded down.
fn oversubscribed(mbps: u64, over_bp: u32) -> u64 {
    let scaled = u128::from(mbps) * u128::from(NO_OVERSUBSCRIPTION_BP) / u128::from(over_bp.max(1));
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// Per NIC: its leaf switch, the Leaf-role switch on its lowest-numbered
/// link to one, as [`Topology::network_hops`] defines it.
fn nic_leaves(topology: &Topology) -> Vec<Option<u32>> {
    topology
        .nics()
        .map(|nic| {
            topology
                .links_of(Endpoint::Nic(nic.id()))
                .iter()
                .filter_map(|&id| topology.link(id))
                .flat_map(|link| [link.a(), link.b()])
                .find_map(|end| match end {
                    Endpoint::Switch(s) => topology
                        .switch(s)
                        .filter(|sw| sw.role == SwitchRole::Leaf)
                        .map(|_| s.get()),
                    _ => None,
                })
        })
        .collect()
}

/// Per switch, `(spine_bp, core_bp)`; see the module documentation.
/// Entries for switches that are not leaves are unused.
fn oversubscription(topology: &Topology) -> (Vec<u32>, Vec<u32>) {
    let count = topology.switch_count();
    // Per switch: the worst oversubscription of its switch-to-switch links.
    let mut worst = vec![NO_OVERSUBSCRIPTION_BP; count];
    for link in topology.links() {
        if let (Endpoint::Switch(a), Endpoint::Switch(b)) = (link.a(), link.b()) {
            for s in [a, b] {
                let w = &mut worst[s.get() as usize];
                *w = (*w).max(link.oversubscription_bp());
            }
        }
    }

    let mut spine_bp = vec![NO_OVERSUBSCRIPTION_BP; count];
    let mut core_bp = vec![NO_OVERSUBSCRIPTION_BP; count];
    for switch in topology.switches() {
        if switch.role != SwitchRole::Leaf {
            continue;
        }
        let id = switch.id.get() as usize;
        let mut core = worst[id];
        for &link_id in topology.links_of(Endpoint::Switch(switch.id)) {
            let Some(link) = topology.link(link_id) else {
                continue;
            };
            let other = if link.a() == Endpoint::Switch(switch.id) {
                link.b()
            } else {
                link.a()
            };
            if let Endpoint::Switch(next) = other {
                if topology
                    .switch(next)
                    .is_some_and(|sw| sw.role == SwitchRole::Spine)
                {
                    core = core.max(worst[next.get() as usize]);
                }
            }
        }
        spine_bp[id] = worst[id];
        core_bp[id] = core;
    }
    (spine_bp, core_bp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_follow_hops() {
        let tiers: Vec<Tier> = (0..=6).map(Tier::from_hops).collect();
        assert_eq!(
            tiers,
            [
                Tier::Nvlink,
                Tier::Leaf,
                Tier::Spine,
                Tier::Spine,
                Tier::Core,
                Tier::Core,
                Tier::Core
            ]
        );
        assert_eq!(Tier::from_hops(u8::MAX), Tier::Core);
    }

    #[test]
    fn tiers_order_fastest_first() {
        assert!(Tier::Nvlink < Tier::Leaf);
        assert!(Tier::Leaf < Tier::Spine);
        assert!(Tier::Spine < Tier::Core);
        let mut sorted = Tier::ALL;
        sorted.sort();
        assert_eq!(sorted, Tier::ALL);
    }

    #[test]
    fn oversubscription_divides_down() {
        assert_eq!(oversubscribed(400_000, 10_000), 400_000);
        assert_eq!(oversubscribed(400_000, 15_000), 266_666);
        assert_eq!(oversubscribed(400_000, 20_000), 200_000);
        assert_eq!(oversubscribed(u64::MAX, 10_000), u64::MAX);
    }
}
