//! Building a [`Topology`] from a [`TopologySpec`], JSON or YAML.
//!
//! [`from_json_str`] and `from_yaml_str` (behind the `yaml` feature) parse a
//! [`TopologySpec`] and hand it to [`from_spec`]. A generated spec runs its
//! generator. An explicit spec is resolved in two steps:
//!
//! 1. Names are checked: no two entries of one kind may share a name, and
//!    every name an entry refers to must exist.
//! 2. Everything is added to a
//!    [`TopologyBuilder`] in the order
//!    given in the spec, and built. The structural rules of
//!    [`validate`](mod@crate::validate) apply as for any other topology.
//!
//! Name checks stop at the first problem. Duplicates are looked for first,
//! kind by kind in the order domains, nodes, GPUs, NICs, switches; then
//! unknown references, entry by entry in the same order, links last.

use std::collections::HashMap;

use thiserror::Error;
use topsched_model::ids::{DomainId, GpuId, NicId, NodeId, PlaneId, RailId, SwitchId};
use topsched_model::topology::Endpoint;

use crate::builder::TopologyBuilder;
use crate::generators;
use crate::graph::Topology;
use crate::spec::TopologySpec;
use crate::TopologyError;

/// Why a topology could not be loaded.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The text is not valid JSON or YAML, or does not have the shape of
    /// a [`TopologySpec`].
    ///
    /// `line` and `column` say where the parser stopped, counting lines
    /// from 1. They are present for syntax errors. They are usually absent
    /// when the syntax is fine but a field is missing, unknown or of the
    /// wrong type: a `kind`-tagged value is read whole before its fields
    /// are checked, and by then the parser has moved on. The message names
    /// the field either way.
    #[error("parse error: {message}")]
    Parse {
        /// The parser's message, which includes the position if known.
        message: String,
        /// The line of the error, if the parser reported one.
        line: Option<usize>,
        /// The column of the error, if the parser reported one.
        column: Option<usize>,
    },

    /// An entry refers to a name that no entry of that kind has.
    #[error("unknown {kind} {name:?}")]
    UnknownReference {
        /// The kind of entry looked for: `"domain"`, `"node"`, `"gpu"`,
        /// `"nic"` or `"switch"`.
        kind: &'static str,
        /// The name that was not found.
        name: String,
    },

    /// Two entries of one kind share a name.
    #[error("duplicate {kind} name {name:?}")]
    DuplicateName {
        /// The kind of entry: `"domain"`, `"node"`, `"gpu"`, `"nic"` or
        /// `"switch"`.
        kind: &'static str,
        /// The repeated name.
        name: String,
    },

    /// A link endpoint is not of the form `nic:NAME`, `switch:NAME` or
    /// `gpu:NAME`. Holds the endpoint as written.
    #[error("bad link endpoint {0:?}: expected \"nic:NAME\", \"switch:NAME\" or \"gpu:NAME\"")]
    BadEndpoint(String),

    /// The spec was understood but does not describe a valid topology.
    #[error(transparent)]
    Topology(#[from] TopologyError),
}

/// Loads a topology from the JSON form of a [`TopologySpec`].
///
/// # Errors
///
/// Returns [`LoadError::Parse`] if the text cannot be parsed, and
/// otherwise whatever [`from_spec`] returns.
pub fn from_json_str(s: &str) -> Result<Topology, LoadError> {
    let spec: TopologySpec = serde_json::from_str(s).map_err(|error| {
        // serde_json reports line 0 when it has no position.
        let known = error.line() > 0;
        LoadError::Parse {
            message: error.to_string(),
            line: known.then(|| error.line()),
            column: known.then(|| error.column()),
        }
    })?;
    from_spec(&spec)
}

/// Loads a topology from the YAML form of a [`TopologySpec`].
///
/// # Errors
///
/// Returns [`LoadError::Parse`] if the text cannot be parsed, and
/// otherwise whatever [`from_spec`] returns.
#[cfg(feature = "yaml")]
pub fn from_yaml_str(s: &str) -> Result<Topology, LoadError> {
    let spec: TopologySpec = serde_norway::from_str(s).map_err(|error| {
        let location = error.location();
        LoadError::Parse {
            message: error.to_string(),
            line: location.as_ref().map(serde_norway::Location::line),
            column: location.as_ref().map(serde_norway::Location::column),
        }
    })?;
    from_spec(&spec)
}

/// Builds the topology `spec` describes.
///
/// # Errors
///
/// * [`LoadError::DuplicateName`], [`LoadError::UnknownReference`] or
///   [`LoadError::BadEndpoint`] if an explicit spec's names do not resolve.
/// * [`LoadError::Topology`] if a generator refuses its parameters or the
///   cluster breaks a validation rule.
pub fn from_spec(spec: &TopologySpec) -> Result<Topology, LoadError> {
    match spec {
        TopologySpec::Generated { generator } => Ok(generators::generate(generator)?),
        TopologySpec::Explicit { .. } => Ok(resolve(spec)?.build()?),
    }
}

/// The entries of one kind, by name.
struct Names<'a> {
    kind: &'static str,
    ids: HashMap<&'a str, u32>,
}

impl<'a> Names<'a> {
    /// Indexes `names`, which yields each entry's name in spec order, or
    /// `None` for an entry without one. An entry's ID is its position.
    fn new(
        kind: &'static str,
        names: impl Iterator<Item = Option<&'a str>>,
    ) -> Result<Self, LoadError> {
        let mut ids = HashMap::new();
        for (id, name) in (0..).zip(names) {
            let Some(name) = name else { continue };
            if ids.insert(name, id).is_some() {
                return Err(LoadError::DuplicateName {
                    kind,
                    name: name.to_owned(),
                });
            }
        }
        Ok(Self { kind, ids })
    }

    fn get(&self, name: &str) -> Result<u32, LoadError> {
        self.ids
            .get(name)
            .copied()
            .ok_or_else(|| LoadError::UnknownReference {
                kind: self.kind,
                name: name.to_owned(),
            })
    }
}

/// Parses a link endpoint such as `nic:node0/nic3`.
fn endpoint(
    text: &str,
    gpus: &Names<'_>,
    nics: &Names<'_>,
    switches: &Names<'_>,
) -> Result<Endpoint, LoadError> {
    let bad = || LoadError::BadEndpoint(text.to_owned());
    let (kind, name) = text.split_once(':').ok_or_else(bad)?;
    if name.is_empty() {
        return Err(bad());
    }
    match kind {
        "nic" => Ok(Endpoint::Nic(NicId::new(nics.get(name)?))),
        "switch" => Ok(Endpoint::Switch(SwitchId::new(switches.get(name)?))),
        "gpu" => Ok(Endpoint::Gpu(GpuId::new(gpus.get(name)?))),
        _ => Err(bad()),
    }
}

/// Resolves the names of an explicit spec and fills a builder.
fn resolve(spec: &TopologySpec) -> Result<TopologyBuilder, LoadError> {
    let TopologySpec::Explicit {
        domains,
        nodes,
        gpus,
        nics,
        switches,
        links,
    } = spec
    else {
        return Ok(TopologyBuilder::new());
    };

    let domain_ids = Names::new("domain", domains.iter().map(|d| Some(d.name.as_str())))?;
    let node_ids = Names::new("node", nodes.iter().map(|n| Some(n.name.as_str())))?;
    let gpu_ids = Names::new("gpu", gpus.iter().map(|g| g.name.as_deref()))?;
    let nic_ids = Names::new("nic", nics.iter().map(|n| Some(n.name.as_str())))?;
    let switch_ids = Names::new("switch", switches.iter().map(|s| Some(s.name.as_str())))?;
    let domain = |name: &str| domain_ids.get(name).map(DomainId::new);
    let node = |name: &str| node_ids.get(name).map(NodeId::new);

    // The builder numbers each kind in insertion order, which is the
    // order of the spec, so a name's position is its ID.
    let mut b = TopologyBuilder::new();
    for entry in domains {
        let parent = entry.parent.as_deref().map(domain).transpose()?;
        b.add_domain(
            entry.level,
            parent,
            entry.name.clone(),
            entry.labels.clone(),
        );
    }
    for entry in nodes {
        b.add_node(domain(&entry.domain)?);
    }
    for entry in gpus {
        b.add_gpu(
            node(&entry.node)?,
            entry.spec.clone(),
            domain(&entry.nvlink_domain)?,
            domain(&entry.pcie_switch)?,
            entry.numa_node,
        );
    }
    for entry in nics {
        b.add_nic(
            node(&entry.node)?,
            RailId::new(entry.rail),
            PlaneId::new(entry.plane),
            domain(&entry.pcie_switch)?,
            entry.numa_node,
            entry.bandwidth_mbps,
        );
    }
    for entry in switches {
        b.add_switch(
            entry.role,
            entry.plane.map(PlaneId::new),
            domain(&entry.domain)?,
        );
    }
    for entry in links {
        b.add_link(
            endpoint(&entry.a, &gpu_ids, &nic_ids, &switch_ids)?,
            endpoint(&entry.b, &gpu_ids, &nic_ids, &switch_ids)?,
            entry.kind,
            entry.bandwidth_mbps,
            entry.oversubscription_bp,
        );
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names<'a>(list: &[Option<&'a str>]) -> Result<Names<'a>, LoadError> {
        Names::new("thing", list.iter().copied())
    }

    #[test]
    fn names_map_to_positions_and_skip_the_unnamed() {
        let things = names(&[Some("a"), None, Some("c")]).unwrap();
        assert_eq!(things.get("a"), Ok(0));
        assert_eq!(things.get("c"), Ok(2));
        assert_eq!(
            things.get("b"),
            Err(LoadError::UnknownReference {
                kind: "thing",
                name: "b".into()
            })
        );
    }

    #[test]
    fn names_reject_a_repeat_but_not_two_unnamed() {
        assert!(names(&[None, None]).is_ok());
        assert_eq!(
            names(&[Some("a"), Some("b"), Some("a")]).err(),
            Some(LoadError::DuplicateName {
                kind: "thing",
                name: "a".into()
            })
        );
    }

    #[test]
    fn endpoints_parse_by_prefix() {
        let gpus = Names::new("gpu", [Some("g")].into_iter()).unwrap();
        let nics = Names::new("nic", [Some("x"), Some("a:b")].into_iter()).unwrap();
        let switches = Names::new("switch", [Some("s/0"), Some("x")].into_iter()).unwrap();
        let parse = |text: &str| endpoint(text, &gpus, &nics, &switches);

        assert_eq!(parse("gpu:g"), Ok(Endpoint::Gpu(GpuId::new(0))));
        assert_eq!(parse("nic:x"), Ok(Endpoint::Nic(NicId::new(0))));
        assert_eq!(parse("switch:x"), Ok(Endpoint::Switch(SwitchId::new(1))));
        assert_eq!(parse("switch:s/0"), Ok(Endpoint::Switch(SwitchId::new(0))));
        // Only the first colon separates the kind from the name.
        assert_eq!(parse("nic:a:b"), Ok(Endpoint::Nic(NicId::new(1))));

        for text in ["", "x", "nic", "nic:", ":x", "NIC:x", "node:x", " nic:x"] {
            assert_eq!(
                parse(text),
                Err(LoadError::BadEndpoint(text.into())),
                "{text:?}"
            );
        }
        assert_eq!(
            parse("nic:g"),
            Err(LoadError::UnknownReference {
                kind: "nic",
                name: "g".into()
            })
        );
        assert_eq!(
            parse("nic: x"),
            Err(LoadError::UnknownReference {
                kind: "nic",
                name: " x".into()
            })
        );
    }

    #[test]
    fn error_messages() {
        let cases = [
            (
                LoadError::UnknownReference {
                    kind: "domain",
                    name: "su9".into(),
                },
                r#"unknown domain "su9""#,
            ),
            (
                LoadError::DuplicateName {
                    kind: "nic",
                    name: "n0".into(),
                },
                r#"duplicate nic name "n0""#,
            ),
            (
                LoadError::BadEndpoint("port:1".into()),
                r#"bad link endpoint "port:1": expected "nic:NAME", "switch:NAME" or "gpu:NAME""#,
            ),
            (
                LoadError::Topology(TopologyError::InvalidParams {
                    generator: "fat_tree",
                    reason: "k must be even and at least 2, got 3".into(),
                }),
                "invalid fat_tree parameters: k must be even and at least 2, got 3",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }
}
