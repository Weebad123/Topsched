//! How a workload is parallelized, and how its ranks communicate.
//!
//! A [`ParallelismShape`] gives the degree of each kind of parallelism. A
//! [`CommProfile`] says which collective each dimension runs and how much
//! data it moves, which the placer uses to decide which ranks must sit close
//! together.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};

/// A kind of parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParallelDim {
    /// Tensor parallelism: layers split across GPUs.
    Tensor,
    /// Pipeline parallelism: stages of the model on different GPUs.
    Pipeline,
    /// Data parallelism: model replicas on different data.
    Data,
    /// Expert parallelism: mixture-of-experts experts spread across GPUs.
    Expert,
    /// Context parallelism: long sequences split across GPUs.
    Context,
}

impl ParallelDim {
    /// Every dimension, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Tensor,
        Self::Pipeline,
        Self::Data,
        Self::Expert,
        Self::Context,
    ];
}

/// The degree of each kind of parallelism in a workload.
///
/// Expert parallelism runs inside data parallelism, so `ep` must divide `dp`
/// and does not add to the world size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "ParallelismShapeRepr")]
pub struct ParallelismShape {
    tp: u32,
    pp: u32,
    dp: u32,
    ep: u32,
    cp: u32,
}

impl ParallelismShape {
    /// Creates a shape.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidQuantity`] if any degree is zero.
    /// * [`ModelError::InvalidShape`] if `ep` does not divide `dp`, or if
    ///   `tp × pp × dp × cp` overflows `u32`.
    pub fn new(tp: u32, pp: u32, dp: u32, ep: u32, cp: u32) -> Result<Self> {
        for (field, value) in [("tp", tp), ("pp", pp), ("dp", dp), ("ep", ep), ("cp", cp)] {
            if value == 0 {
                return Err(ModelError::InvalidQuantity {
                    field,
                    value: 0,
                    reason: "a parallelism degree must be at least 1",
                });
            }
        }
        if !dp.is_multiple_of(ep) {
            return Err(ModelError::InvalidShape {
                reason: format!("expert parallelism {ep} does not divide data parallelism {dp}"),
            });
        }
        let world = tp
            .checked_mul(pp)
            .and_then(|n| n.checked_mul(dp))
            .and_then(|n| n.checked_mul(cp));
        if world.is_none() {
            return Err(ModelError::InvalidShape {
                reason: format!("world size {tp} x {pp} x {dp} x {cp} overflows u32"),
            });
        }
        Ok(Self { tp, pp, dp, ep, cp })
    }

    /// Tensor-parallel degree.
    #[must_use]
    pub fn tp(&self) -> u32 {
        self.tp
    }

    /// Pipeline-parallel degree.
    #[must_use]
    pub fn pp(&self) -> u32 {
        self.pp
    }

    /// Data-parallel degree.
    #[must_use]
    pub fn dp(&self) -> u32 {
        self.dp
    }

    /// Expert-parallel degree. Always divides [`ParallelismShape::dp`].
    #[must_use]
    pub fn ep(&self) -> u32 {
        self.ep
    }

    /// Context-parallel degree.
    #[must_use]
    pub fn cp(&self) -> u32 {
        self.cp
    }

    /// The degree of `dim`.
    #[must_use]
    pub fn degree(&self, dim: ParallelDim) -> u32 {
        match dim {
            ParallelDim::Tensor => self.tp,
            ParallelDim::Pipeline => self.pp,
            ParallelDim::Data => self.dp,
            ParallelDim::Expert => self.ep,
            ParallelDim::Context => self.cp,
        }
    }

    /// Total number of ranks: `tp × pp × dp × cp`.
    #[must_use]
    pub fn world_size(&self) -> u32 {
        // `new` checked that this product fits.
        self.tp * self.pp * self.dp * self.cp
    }

    /// How many ranks must share one NVLink domain: the tensor-parallel degree.
    #[must_use]
    pub fn nvlink_group_size(&self) -> u32 {
        self.tp
    }

    /// Whether the workload runs on exactly one GPU.
    #[must_use]
    pub fn is_single_gpu(&self) -> bool {
        self.world_size() == 1
    }
}

#[derive(Deserialize)]
struct ParallelismShapeRepr {
    tp: u32,
    pp: u32,
    dp: u32,
    ep: u32,
    cp: u32,
}

impl TryFrom<ParallelismShapeRepr> for ParallelismShape {
    type Error = ModelError;

    fn try_from(r: ParallelismShapeRepr) -> Result<Self> {
        Self::new(r.tp, r.pp, r.dp, r.ep, r.cp)
    }
}

/// A collective communication pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Collective {
    /// Every rank ends with the reduction of all ranks' data.
    AllReduce,
    /// Every rank ends with every rank's data.
    AllGather,
    /// Every rank ends with one shard of the reduction.
    ReduceScatter,
    /// Every rank sends a distinct shard to every other rank.
    AllToAll,
    /// Ranks exchange data pairwise with neighbours.
    PointToPoint,
}

/// The traffic one parallelism dimension generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CommEntry {
    /// The collective the dimension runs.
    pub collective: Collective,
    /// Bytes each rank sends per training or inference step; zero if unknown.
    pub bytes_per_step: u64,
}

/// The traffic of each parallelism dimension, at most one entry per dimension.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CommProfile {
    entries: BTreeMap<ParallelDim, CommEntry>,
}

impl CommProfile {
    /// Creates a profile from explicit entries.
    #[must_use]
    pub fn new(entries: BTreeMap<ParallelDim, CommEntry>) -> Self {
        Self { entries }
    }

    /// The conventional collective for each dimension of `shape` whose
    /// degree exceeds 1, with `bytes_per_step` left at zero.
    #[must_use]
    pub fn default_for(shape: &ParallelismShape) -> Self {
        let entries = ParallelDim::ALL
            .into_iter()
            .filter(|&dim| shape.degree(dim) > 1)
            .map(|dim| {
                (
                    dim,
                    CommEntry {
                        collective: default_collective(dim),
                        bytes_per_step: 0,
                    },
                )
            })
            .collect();
        Self { entries }
    }

    /// The entry for `dim`, if the profile has one.
    #[must_use]
    pub fn get(&self, dim: ParallelDim) -> Option<&CommEntry> {
        self.entries.get(&dim)
    }

    /// All entries, ordered by dimension.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<ParallelDim, CommEntry> {
        &self.entries
    }
}

const fn default_collective(dim: ParallelDim) -> Collective {
    match dim {
        ParallelDim::Tensor => Collective::AllReduce,
        ParallelDim::Pipeline => Collective::PointToPoint,
        ParallelDim::Data => Collective::AllReduce,
        ParallelDim::Expert => Collective::AllToAll,
        ParallelDim::Context => Collective::AllGather,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_degree_names_the_field() {
        let cases = [
            ("tp", ParallelismShape::new(0, 1, 1, 1, 1)),
            ("pp", ParallelismShape::new(1, 0, 1, 1, 1)),
            ("dp", ParallelismShape::new(1, 1, 0, 1, 1)),
            ("ep", ParallelismShape::new(1, 1, 1, 0, 1)),
            ("cp", ParallelismShape::new(1, 1, 1, 1, 0)),
        ];
        for (expected, result) in cases {
            assert!(
                matches!(result, Err(ModelError::InvalidQuantity { field, value: 0, .. }) if field == expected),
                "{expected}"
            );
        }
    }

    #[test]
    fn ep_must_divide_dp() {
        assert!(ParallelismShape::new(1, 1, 8, 4, 1).is_ok());
        assert!(ParallelismShape::new(1, 1, 8, 8, 1).is_ok());
        assert!(matches!(
            ParallelismShape::new(1, 1, 8, 3, 1).unwrap_err(),
            ModelError::InvalidShape { .. }
        ));
        assert!(ParallelismShape::new(1, 1, 4, 8, 1).is_err());
    }

    #[test]
    fn world_size_overflow_boundary() {
        // 2^16 x 2^16 = 2^32 overflows; one less fits.
        assert!(matches!(
            ParallelismShape::new(1 << 16, 1, 1 << 16, 1, 1).unwrap_err(),
            ModelError::InvalidShape { .. }
        ));
        let max = ParallelismShape::new(u32::MAX, 1, 1, 1, 1).unwrap();
        assert_eq!(max.world_size(), u32::MAX);
        assert!(ParallelismShape::new(u32::MAX, 2, 1, 1, 1).is_err());
        assert!(ParallelismShape::new(1, 1, 1, 1, u32::MAX).is_ok());
    }

    #[test]
    fn derived_sizes() {
        let s = ParallelismShape::new(8, 4, 16, 4, 2).unwrap();
        assert_eq!(s.world_size(), 8 * 4 * 16 * 2);
        assert_eq!(s.nvlink_group_size(), 8);
        assert!(!s.is_single_gpu());
        assert!(ParallelismShape::new(1, 1, 1, 1, 1)
            .unwrap()
            .is_single_gpu());
        // Expert parallelism alone cannot exceed one GPU, since ep | dp = 1.
        assert!(ParallelismShape::new(1, 1, 1, 2, 1).is_err());
    }

    #[test]
    fn default_profile_for_full_shape() {
        let p = CommProfile::default_for(&ParallelismShape::new(2, 2, 2, 2, 2).unwrap());
        let got: Vec<_> = p
            .entries()
            .iter()
            .map(|(d, e)| (*d, e.collective, e.bytes_per_step))
            .collect();
        assert_eq!(
            got,
            [
                (ParallelDim::Tensor, Collective::AllReduce, 0),
                (ParallelDim::Pipeline, Collective::PointToPoint, 0),
                (ParallelDim::Data, Collective::AllReduce, 0),
                (ParallelDim::Expert, Collective::AllToAll, 0),
                (ParallelDim::Context, Collective::AllGather, 0),
            ]
        );
    }

    #[test]
    fn default_profile_skips_degree_one() {
        let single = ParallelismShape::new(1, 1, 1, 1, 1).unwrap();
        assert!(CommProfile::default_for(&single).entries().is_empty());

        let tp_only = CommProfile::default_for(&ParallelismShape::new(8, 1, 1, 1, 1).unwrap());
        assert_eq!(tp_only.entries().len(), 1);
        assert_eq!(
            tp_only.get(ParallelDim::Tensor).unwrap().collective,
            Collective::AllReduce
        );
        assert!(tp_only.get(ParallelDim::Data).is_none());
    }
}
