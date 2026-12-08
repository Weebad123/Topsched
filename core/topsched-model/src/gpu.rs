//! GPU hardware: models, per-device specifications and MIG slicing.

use core::fmt;

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::{ModelError, Result};

/// Longest permitted name for [`GpuModel::Other`], in characters.
pub const MAX_OTHER_MODEL_LEN: usize = 32;

/// Longest permitted [`MigProfile`] name, in characters.
pub const MAX_MIG_NAME_LEN: usize = 32;

/// Largest number of compute slices a [`MigProfile`] may claim.
pub const MAX_MIG_COMPUTE_SLICES: u8 = 7;

/// A GPU product.
///
/// Serialized in kebab case: `"h100-sxm"`, `"gb200"`, or `{"other": "name"}`.
/// Built-in models sort in declaration order, followed by every
/// [`GpuModel::Other`] sorted by name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum GpuModel {
    /// NVIDIA H100 SXM.
    H100Sxm,
    /// NVIDIA H200 SXM.
    H200Sxm,
    /// NVIDIA B200.
    B200,
    /// NVIDIA GB200.
    Gb200,
    /// NVIDIA B300.
    B300,
    /// Any other model, named by 1–32 characters from `[a-z0-9-]`.
    ///
    /// Build this variant with [`GpuModel::other`]. Deserialization applies
    /// the same check, but writing the variant out by hand does not.
    Other(#[serde(deserialize_with = "deserialize_other_name")] String),
}

impl GpuModel {
    /// Creates an [`GpuModel::Other`] after validating its name.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidId`] unless `name` is 1–32 characters
    /// from `[a-z0-9-]`.
    pub fn other(name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        validate_other_name(&name)?;
        Ok(Self::Other(name))
    }
}

impl fmt::Display for GpuModel {
    /// Writes the wire name, or `other:<name>` for [`GpuModel::Other`] so it
    /// can never be mistaken for a built-in model.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::H100Sxm => f.write_str("h100-sxm"),
            Self::H200Sxm => f.write_str("h200-sxm"),
            Self::B200 => f.write_str("b200"),
            Self::Gb200 => f.write_str("gb200"),
            Self::B300 => f.write_str("b300"),
            Self::Other(name) => write!(f, "other:{name}"),
        }
    }
}

fn validate_other_name(name: &str) -> Result<()> {
    let allowed = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-';

    let reason = if name.is_empty() {
        "must not be empty"
    } else if !name.bytes().all(|b| allowed(&b)) {
        "must contain only lowercase letters, digits and '-'"
    } else if name.len() > MAX_OTHER_MODEL_LEN {
        "must be at most 32 characters long"
    } else {
        return Ok(());
    };
    Err(ModelError::invalid_id("GpuModel", name, reason))
}

fn deserialize_other_name<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let name = String::deserialize(deserializer)?;
    validate_other_name(&name).map_err(serde::de::Error::custom)?;
    Ok(name)
}

/// The capabilities of one physical GPU.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "GpuSpecRepr")]
pub struct GpuSpec {
    model: GpuModel,
    memory_mib: u64,
    nvlink_bandwidth_mbps: u64,
    mig_capable: bool,
}

impl GpuSpec {
    /// Creates a specification.
    ///
    /// An `nvlink_bandwidth_mbps` of zero means the GPU has no NVLink.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidQuantity`] if `memory_mib` is zero.
    pub fn new(
        model: GpuModel,
        memory_mib: u64,
        nvlink_bandwidth_mbps: u64,
        mig_capable: bool,
    ) -> Result<Self> {
        if memory_mib == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "memory_mib",
                value: memory_mib,
                reason: "a GPU must have memory",
            });
        }
        Ok(Self {
            model,
            memory_mib,
            nvlink_bandwidth_mbps,
            mig_capable,
        })
    }

    /// The GPU product.
    #[must_use]
    pub fn model(&self) -> &GpuModel {
        &self.model
    }

    /// Device memory, in mebibytes. Never zero.
    #[must_use]
    pub fn memory_mib(&self) -> u64 {
        self.memory_mib
    }

    /// NVLink bandwidth, in megabits per second. Zero if there is no NVLink.
    #[must_use]
    pub fn nvlink_bandwidth_mbps(&self) -> u64 {
        self.nvlink_bandwidth_mbps
    }

    /// Whether the GPU can be partitioned with MIG.
    #[must_use]
    pub fn mig_capable(&self) -> bool {
        self.mig_capable
    }
}

/// Unvalidated wire form of [`GpuSpec`].
#[derive(Deserialize)]
struct GpuSpecRepr {
    model: GpuModel,
    memory_mib: u64,
    nvlink_bandwidth_mbps: u64,
    mig_capable: bool,
}

impl TryFrom<GpuSpecRepr> for GpuSpec {
    type Error = ModelError;

    fn try_from(repr: GpuSpecRepr) -> Result<Self> {
        Self::new(
            repr.model,
            repr.memory_mib,
            repr.nvlink_bandwidth_mbps,
            repr.mig_capable,
        )
    }
}

/// A MIG (Multi-Instance GPU) partition size, such as `1g.10gb`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "MigProfileRepr")]
pub struct MigProfile {
    name: String,
    compute_slices: u8,
    memory_mib: u64,
}

impl MigProfile {
    /// Creates a profile.
    ///
    /// # Errors
    ///
    /// * [`ModelError::InvalidId`] unless `name` is 1–32 characters from
    ///   `[a-z0-9.+-]`.
    /// * [`ModelError::InvalidQuantity`] unless `compute_slices` is in
    ///   `1..=7` and `memory_mib` is non-zero.
    pub fn new(name: impl Into<String>, compute_slices: u8, memory_mib: u64) -> Result<Self> {
        let name = name.into();
        validate_mig_name(&name)?;
        if !(1..=MAX_MIG_COMPUTE_SLICES).contains(&compute_slices) {
            return Err(ModelError::InvalidQuantity {
                field: "compute_slices",
                value: u64::from(compute_slices),
                reason: "must be between 1 and 7",
            });
        }
        if memory_mib == 0 {
            return Err(ModelError::InvalidQuantity {
                field: "memory_mib",
                value: memory_mib,
                reason: "a MIG profile must have memory",
            });
        }
        Ok(Self {
            name,
            compute_slices,
            memory_mib,
        })
    }

    /// The profile name, such as `1g.10gb`.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of compute slices claimed, in `1..=7`.
    #[must_use]
    pub fn compute_slices(&self) -> u8 {
        self.compute_slices
    }

    /// Memory claimed, in mebibytes. Never zero.
    #[must_use]
    pub fn memory_mib(&self) -> u64 {
        self.memory_mib
    }

    /// Whether one instance of this profile can be carved out of `spec`:
    /// the GPU must support MIG and have at least as much memory as the
    /// profile claims.
    #[must_use]
    pub fn fits_in(&self, spec: &GpuSpec) -> bool {
        spec.mig_capable && self.memory_mib <= spec.memory_mib
    }
}

fn validate_mig_name(name: &str) -> Result<()> {
    let allowed =
        |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'+' | b'-');

    let reason = if name.is_empty() {
        "must not be empty"
    } else if !name.bytes().all(allowed) {
        "must contain only lowercase letters, digits, '.', '+' and '-'"
    } else if name.len() > MAX_MIG_NAME_LEN {
        "must be at most 32 characters long"
    } else {
        return Ok(());
    };
    Err(ModelError::invalid_id("MigProfile", name, reason))
}

/// Unvalidated wire form of [`MigProfile`].
#[derive(Deserialize)]
struct MigProfileRepr {
    name: String,
    compute_slices: u8,
    memory_mib: u64,
}

impl TryFrom<MigProfileRepr> for MigProfile {
    type Error = ModelError;

    fn try_from(repr: MigProfileRepr) -> Result<Self> {
        Self::new(repr.name, repr.compute_slices, repr.memory_mib)
    }
}

/// How much of a GPU a consumer gets.
///
/// Serialized as `"whole"` or `{"mig": {…}}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuSlice {
    /// The entire device.
    Whole,
    /// One MIG instance of the given profile.
    Mig(MigProfile),
}

impl GpuSlice {
    /// Whether this is the entire device.
    #[must_use]
    pub fn is_whole(&self) -> bool {
        matches!(self, Self::Whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(memory_mib: u64, mig_capable: bool) -> GpuSpec {
        GpuSpec::new(GpuModel::H100Sxm, memory_mib, 900_000, mig_capable).unwrap()
    }

    #[test]
    fn other_model_accepts_valid_names() {
        for name in ["a", "l40s", "rtx-6000-ada", "-", "0"] {
            assert_eq!(
                GpuModel::other(name).unwrap(),
                GpuModel::Other(name.to_owned())
            );
        }
    }

    #[test]
    fn other_model_rejects_invalid_names() {
        for name in ["", "L40S", "a100 sxm", "a_100", "a.100", "é"] {
            let err = GpuModel::other(name).unwrap_err();
            assert!(
                matches!(
                    err,
                    ModelError::InvalidId {
                        kind: "GpuModel",
                        ..
                    }
                ),
                "{name:?} gave {err:?}"
            );
        }
    }

    #[test]
    fn other_model_length_boundary() {
        assert!(GpuModel::other("a".repeat(MAX_OTHER_MODEL_LEN)).is_ok());
        assert!(GpuModel::other("a".repeat(MAX_OTHER_MODEL_LEN + 1)).is_err());
    }

    #[test]
    fn display_matches_the_wire_name() {
        let builtins = [
            GpuModel::H100Sxm,
            GpuModel::H200Sxm,
            GpuModel::B200,
            GpuModel::Gb200,
            GpuModel::B300,
        ];
        for model in builtins {
            let wire = serde_json::to_value(&model).unwrap();
            assert_eq!(wire.as_str(), Some(model.to_string().as_str()));
        }
        assert_eq!(GpuModel::other("b200").unwrap().to_string(), "other:b200");
    }

    #[test]
    fn builtins_sort_before_other() {
        assert!(GpuModel::H100Sxm < GpuModel::B300);
        assert!(GpuModel::B300 < GpuModel::other("a").unwrap());
        assert!(GpuModel::other("a").unwrap() < GpuModel::other("b").unwrap());
    }

    #[test]
    fn spec_exposes_its_fields() {
        let s = GpuSpec::new(GpuModel::B200, 183_359, 1_800_000, true).unwrap();
        assert_eq!(s.model(), &GpuModel::B200);
        assert_eq!(s.memory_mib(), 183_359);
        assert_eq!(s.nvlink_bandwidth_mbps(), 1_800_000);
        assert!(s.mig_capable());
    }

    #[test]
    fn spec_memory_boundary() {
        assert_eq!(
            GpuSpec::new(GpuModel::B200, 0, 0, false).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "memory_mib",
                value: 0,
                reason: "a GPU must have memory"
            }
        );
        assert!(GpuSpec::new(GpuModel::B200, 1, 0, false).is_ok());
        assert!(GpuSpec::new(GpuModel::B200, u64::MAX, u64::MAX, false).is_ok());
    }

    #[test]
    fn mig_compute_slices_boundary() {
        let slices_err = |n| MigProfile::new("p", n, 1).unwrap_err();
        assert!(matches!(
            slices_err(0),
            ModelError::InvalidQuantity {
                field: "compute_slices",
                value: 0,
                ..
            }
        ));
        for n in 1..=7 {
            assert_eq!(MigProfile::new("p", n, 1).unwrap().compute_slices(), n);
        }
        assert!(matches!(
            slices_err(8),
            ModelError::InvalidQuantity {
                field: "compute_slices",
                value: 8,
                ..
            }
        ));
        assert!(MigProfile::new("p", u8::MAX, 1).is_err());
    }

    #[test]
    fn mig_memory_boundary() {
        assert!(matches!(
            MigProfile::new("p", 1, 0).unwrap_err(),
            ModelError::InvalidQuantity {
                field: "memory_mib",
                value: 0,
                ..
            }
        ));
        assert!(MigProfile::new("p", 1, 1).is_ok());
    }

    #[test]
    fn mig_name_rules() {
        for name in ["1g.10gb", "2g.20gb+me", "1c.3g.40gb", "7g.80gb"] {
            assert_eq!(MigProfile::new(name, 1, 1).unwrap().name(), name);
        }
        for name in ["", "1G.10GB", "1g 10gb", "1g/10gb"] {
            assert!(matches!(
                MigProfile::new(name, 1, 1).unwrap_err(),
                ModelError::InvalidId {
                    kind: "MigProfile",
                    ..
                }
            ));
        }
        assert!(MigProfile::new("a".repeat(MAX_MIG_NAME_LEN), 1, 1).is_ok());
        assert!(MigProfile::new("a".repeat(MAX_MIG_NAME_LEN + 1), 1, 1).is_err());
    }

    #[test]
    fn fits_in_memory_boundary() {
        let profile = MigProfile::new("1g.10gb", 1, 10_240).unwrap();
        assert!(profile.fits_in(&spec(10_241, true)));
        assert!(profile.fits_in(&spec(10_240, true)));
        assert!(!profile.fits_in(&spec(10_239, true)));
    }

    #[test]
    fn fits_in_requires_mig_capability() {
        let profile = MigProfile::new("1g.10gb", 1, 10_240).unwrap();
        assert!(!profile.fits_in(&spec(81_559, false)));
    }

    #[test]
    fn slice_is_whole() {
        assert!(GpuSlice::Whole.is_whole());
        assert!(!GpuSlice::Mig(MigProfile::new("1g.10gb", 1, 10_240).unwrap()).is_whole());
    }
}
