//! The cluster topology graph for the topsched scheduler.
//!
//! This crate turns a cluster description into a [`Topology`]: an
//! immutable, validated graph with the indices placement needs already
//! computed. It builds on the element types of [`topsched_model`].
//!
//! # Conventions
//!
//! * Domains form a containment tree with exactly one root, at Site level.
//! * Levels may be skipped, but a child's level is always strictly narrower
//!   than its parent's.
//! * A Leaf-level domain is a rail group.
//! * An NvlinkDomain-level domain contains the nodes whose GPUs share
//!   NVLink: one node on HGX systems, one rack on NVL72 systems.
//! * Each Node-level domain holds exactly one node. Each node has one or
//!   more PcieSwitch-level child domains.
//! * NVLink and PCIe connectivity are implied by domain membership. There
//!   are no NvSwitch switches and no NVLink or PCIe links.
//! * Links describe the network fabric only: NIC to switch, and switch to
//!   switch.
//!
//! # Module map
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`builder`] | [`TopologyBuilder`], which assigns IDs and collects elements. |
//! | [`mod@validate`] | The structural rules and [`ValidationIssue`]. |
//! | [`graph`] | [`Topology`]: storage, indices and accessors. |
//! | [`query`] | Ancestor, distance and uplink queries on [`Topology`]. |
//! | [`generators`] | Parameterised generators for common cluster shapes. |
//! | [`spec`] | [`TopologySpec`], the declarative description format. |
//! | [`loader`] | Building a [`Topology`] from a spec, JSON or YAML. |
//!
//! Every topology, whatever its source, is assembled through
//! [`TopologyBuilder`] and so passes the same validation. See
//! [`TopologyBuilder`] for an example.
//!
//! # Features
//!
//! * `yaml` — enables `loader::from_yaml_str`. Off by default.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use thiserror::Error;

pub mod builder;
pub mod generators;
pub mod graph;
pub mod loader;
pub mod query;
pub mod spec;
pub mod validate;

pub use topsched_model;

pub use crate::builder::{TopologyBuilder, TopologyParts};
pub use crate::generators::GeneratorSpec;
pub use crate::graph::Topology;
pub use crate::loader::LoadError;
pub use crate::spec::TopologySpec;
pub use crate::validate::{validate, ElementId, ValidationIssue};

/// Why a [`Topology`] could not be built.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TopologyError {
    /// The description broke one or more validation rules. Holds every
    /// issue found, ordered by rule number and then by element ID; never
    /// empty.
    #[error("invalid topology: {} validation issue(s), first: {}", .0.len(), first(.0))]
    Invalid(Vec<ValidationIssue>),

    /// A generator was given parameters it cannot build a cluster from,
    /// such as a zero count. Nothing was built.
    #[error("invalid {generator} parameters: {reason}")]
    InvalidParams {
        /// The generator, named as in [`GeneratorSpec`]: `"fat_tree"`,
        /// `"hgx_superpod"`, `"nvl72_su"` or `"dual_plane"`.
        generator: &'static str,
        /// Which parameter is wrong and why.
        reason: String,
    },
}

impl TopologyError {
    /// The validation issues behind this error. Empty unless this is
    /// [`TopologyError::Invalid`].
    #[must_use]
    pub fn issues(&self) -> &[ValidationIssue] {
        match self {
            Self::Invalid(issues) => issues,
            Self::InvalidParams { .. } => &[],
        }
    }
}

fn first(issues: &[ValidationIssue]) -> String {
    issues
        .first()
        .map_or_else(|| "none".to_owned(), ToString::to_string)
}
