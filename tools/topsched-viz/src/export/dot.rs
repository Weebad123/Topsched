//! A topology, and the part of it one allocation uses, as Graphviz
//! DOT.
//!
//! ```
//! # use topsched_viz::export::dot::{topology_dot, DotLevel, DotOpts};
//! # use topsched_viz::topsched_core::topology::generators::{GeneratorSpec, HgxSuperpodParams};
//! # use topsched_viz::topsched_core::topology::loader::from_spec;
//! # use topsched_viz::topsched_core::topology::spec::TopologySpec;
//! # let spec = TopologySpec::Generated {
//! #     generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
//! # };
//! # let topology = from_spec(&spec).unwrap();
//! let dot = topology_dot(&topology, &DotOpts::at(DotLevel::Switches))?;
//! assert!(dot.starts_with("graph topology {"));
//! // Every node, with its eight NICs, is too much of 256 GPUs for a
//! // limit of 100.
//! let mut full = DotOpts::at(DotLevel::Full);
//! full.max_full_gpus = 100;
//! assert!(topology_dot(&topology, &full).is_err());
//! # Ok::<(), topsched_viz::VizError>(())
//! ```
//!
//! # What is drawn
//!
//! [`topology_dot`] draws the cluster at one of three [levels](DotLevel):
//!
//! | Level | Graph nodes | Edges |
//! | --- | --- | --- |
//! | [`Switches`](DotLevel::Switches) | The fabric switches. | The links between switches. |
//! | [`Domains`](DotLevel::Domains) | The switches, and a box for every NVLink domain. | The links between switches; and between an NVLink domain and a switch one edge for all the NIC links that join them, with their number. |
//! | [`Full`](DotLevel::Full) | The switches, every NIC, and a box for the GPUs of every node. | Every link. |
//!
//! [`placement_dot`] draws one allocation: its GPUs with their ranks,
//! the NICs its ranks send through, the leaf switches those are
//! cabled to, and the links and switches on the shortest paths
//! between those leaves.
//!
//! # How it is drawn
//!
//! * **Domains are clusters.** A domain that is shown is a
//!   `subgraph cluster_d{id}`, labelled with its name, inside the
//!   cluster of the domain above it. The fabric's own levels — planes,
//!   spine groups, Leaf-level domains — are shown where they hold
//!   something; NVLink domains at `Domains` and `Full`; nodes at
//!   `Full`.
//! * **A link says what it carries**: its bandwidth, `400G`, and its
//!   oversubscription where that is above 1:1, `400G 2:1`.
//! * **Health is a line style and a word**, never a colour alone, and
//!   only if [`DotOpts::include_health`] asks for it and
//!   [`DotOpts::health`] has the scheduler's view of it. What is to be
//!   avoided is `dashed` and labelled `degraded`; what is excluded is
//!   `dotted` and labelled `excluded`.
//! * **A highlighted allocation** has its NVLink domains filled and
//!   labelled with its workload, and — with
//!   [`crossed_links`](HighlightSpec::crossed_links) — the links it
//!   crosses drawn `bold`.
//! * **IDs are safe.** A graph node's ID is made of a prefix and the
//!   element's number, and every ID and label goes through
//!   [`dot_id`] or is quoted with its quotes, backslashes and line
//!   ends escaped: a name cannot break out of its string.
//! * **The order is the IDs'.** Clusters, nodes and edges are written
//!   in the order of their elements' IDs, so the same topology gives
//!   the same bytes.
//!
//! # The links an allocation crosses
//!
//! [`crossed_links`] takes them from the topology, and invents
//! nothing: for every rank the link from its NIC to the NIC's leaf
//! switch; and between every two of those leaf switches that the
//! topology's leaf distances say are joined, every link between
//! switches that lies on a shortest path — one whose ends are as far
//! from the two leaves, by the topology's own links, as the leaf
//! distance allows. Links the allocation has reserved bandwidth on
//! are among them whatever the paths.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use topsched_core::index::HealthView;
use topsched_core::model::allocation::Allocation;
use topsched_core::model::health::Placeability;
use topsched_core::model::ids::{DomainId, GpuId, LinkId, NicId, NodeId, SwitchId};
use topsched_core::model::topology::{
    Endpoint, Link, SwitchRole, TopologyLevel, NO_OVERSUBSCRIPTION_BP,
};
use topsched_core::topology::Topology;

use crate::{Result, VizError};

/// The most GPUs a cluster may have to be drawn at
/// [`DotLevel::Full`], unless [`DotOpts::max_full_gpus`] says
/// otherwise.
pub const DEFAULT_MAX_FULL_GPUS: u32 = 1_024;

/// The fill of a highlighted allocation's NVLink domains: the
/// Okabe-Ito sky blue, light enough for black text.
const HIGHLIGHT_FILL: &str = "#56B4E9";

/// How much of a topology [`topology_dot`] draws. See
/// [the module documentation](self#what-is-drawn).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DotLevel {
    /// The switches and the links between them.
    Switches,
    /// The switches, and the NVLink domains in their Leaf-level
    /// domains.
    #[default]
    Domains,
    /// Every node and every NIC. Only of clusters of at most
    /// [`DotOpts::max_full_gpus`] GPUs.
    Full,
}

/// An allocation to pick out in a drawing of the topology.
#[derive(Clone, Copy, Debug)]
pub struct HighlightSpec<'a> {
    /// The allocation.
    pub allocation: &'a Allocation,
    /// Whether the [links it crosses](crossed_links) are drawn bold.
    pub crossed_links: bool,
}

/// What [`topology_dot`] draws, and how.
#[derive(Clone, Copy, Debug)]
pub struct DotOpts<'a> {
    /// How much of the topology.
    pub level: DotLevel,
    /// An allocation to pick out.
    pub highlight: Option<HighlightSpec<'a>>,
    /// Whether what is degraded or excluded is drawn so. It is, if
    /// this is set and [`health`](Self::health) is given.
    pub include_health: bool,
    /// The scheduler's view of the cluster's health: a snapshot's
    /// [`health`](topsched_core::index::ClusterSnapshot::health). A
    /// topology knows nothing of health itself.
    pub health: Option<&'a HealthView>,
    /// The most GPUs a cluster may have to be drawn at
    /// [`DotLevel::Full`].
    pub max_full_gpus: u32,
}

impl Default for DotOpts<'_> {
    /// The `Domains` level, nothing picked out, no health, and
    /// [`DEFAULT_MAX_FULL_GPUS`].
    fn default() -> Self {
        Self::at(DotLevel::default())
    }
}

impl<'a> DotOpts<'a> {
    /// The defaults, at `level`.
    #[must_use]
    pub const fn at(level: DotLevel) -> Self {
        Self {
            level,
            highlight: None,
            include_health: false,
            health: None,
            max_full_gpus: DEFAULT_MAX_FULL_GPUS,
        }
    }

    /// The options, with `allocation` picked out and the links it
    /// crosses drawn bold.
    #[must_use]
    pub const fn highlighting(mut self, allocation: &'a Allocation) -> Self {
        self.highlight = Some(HighlightSpec {
            allocation,
            crossed_links: true,
        });
        self
    }

    /// The options, with the health `health` knows of drawn.
    #[must_use]
    pub const fn with_health(mut self, health: &'a HealthView) -> Self {
        self.include_health = true;
        self.health = Some(health);
        self
    }
}

// ---------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------

/// `text` as a quoted DOT string: quotes and backslashes escaped,
/// line ends written `\n`, other control characters left out.
fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `text` as a DOT ID: as it is if it is a plain identifier — letters,
/// digits and underscores, not starting with a digit, and no keyword
/// of the language — and otherwise
/// a quoted string with its quotes and backslashes escaped, so that
/// whatever a name holds it stays one ID.
///
/// ```
/// use topsched_viz::export::dot::dot_id;
///
/// assert_eq!(dot_id("sw12"), "sw12");
/// assert_eq!(dot_id("su0/rack3"), "\"su0/rack3\"");
/// assert_eq!(dot_id("a\"]; evil -- b; x [l=\""), "\"a\\\"]; evil -- b; x [l=\\\"\"");
/// assert_eq!(dot_id(""), "\"\"");
/// assert_eq!(dot_id("Node"), "\"Node\"");
/// ```
#[must_use]
pub fn dot_id(text: &str) -> String {
    const KEYWORDS: [&str; 6] = ["node", "edge", "graph", "digraph", "subgraph", "strict"];
    let plain = text
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !KEYWORDS.contains(&text.to_ascii_lowercase().as_str());
    if plain {
        text.to_owned()
    } else {
        quoted(text)
    }
}

/// A bandwidth in a few characters: `400G`, `2500M`.
fn bandwidth(mbps: u64) -> String {
    if mbps >= 1_000 && mbps.is_multiple_of(1_000) {
        format!("{}G", mbps / 1_000)
    } else {
        format!("{mbps}M")
    }
}

/// An oversubscription as a ratio, if it is above 1:1: `2:1`,
/// `1.5:1`.
fn oversubscription(bp: u32) -> Option<String> {
    if bp <= NO_OVERSUBSCRIPTION_BP {
        return None;
    }
    let (whole, part) = (bp / 10_000, bp % 10_000);
    let mut ratio = whole.to_string();
    if part > 0 {
        let digits = format!("{part:04}");
        ratio.push('.');
        ratio.push_str(digits.trim_end_matches('0'));
    }
    ratio.push_str(":1");
    Some(ratio)
}

/// What a link carries: its bandwidth, and its oversubscription if it
/// has any.
fn link_label(link: &Link) -> String {
    let mut label = bandwidth(link.bandwidth_mbps());
    if let Some(ratio) = oversubscription(link.oversubscription_bp()) {
        label.push(' ');
        label.push_str(&ratio);
    }
    label
}

const fn role(role: SwitchRole) -> &'static str {
    match role {
        SwitchRole::Leaf => "leaf",
        SwitchRole::Spine => "spine",
        SwitchRole::Core => "core",
        SwitchRole::NvSwitch => "nvswitch",
    }
}

/// The word for a health that is not good; `None` for what may be
/// placed on.
const fn health_word(placeability: Placeability) -> Option<&'static str> {
    match placeability {
        Placeability::Placeable => None,
        Placeability::Avoid => Some("degraded"),
        Placeability::Excluded => Some("excluded"),
    }
}

/// The line style of a health that is not good.
const fn health_style(placeability: Placeability) -> Option<&'static str> {
    match placeability {
        Placeability::Placeable => None,
        Placeability::Avoid => Some("dashed"),
        Placeability::Excluded => Some("dotted"),
    }
}

/// The attributes of a statement, in brackets; nothing of none.
fn attributes(pairs: &[(&str, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let body: Vec<String> = pairs
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    format!(" [{}]", body.join(", "))
}

// ---------------------------------------------------------------------
// The links an allocation crosses
// ---------------------------------------------------------------------

/// The other end of `link` from the switch `from`, if it is a switch.
fn switch_ends(link: &Link) -> Option<(SwitchId, SwitchId)> {
    match (link.a(), link.b()) {
        (Endpoint::Switch(a), Endpoint::Switch(b)) => Some((a, b)),
        _ => None,
    }
}

/// The link from `nic` to its leaf switch, and the switch: the
/// Leaf-role switch on the NIC's lowest-numbered link to one, as the
/// topology's hop counts take it.
fn leaf_of(topology: &Topology, nic: NicId) -> Option<(LinkId, SwitchId)> {
    let mut links: Vec<LinkId> = topology.links_of(Endpoint::Nic(nic)).to_vec();
    links.sort_unstable();
    links.into_iter().find_map(|id| {
        let link = topology.link(id)?;
        let other = match (link.a(), link.b()) {
            (Endpoint::Nic(end), Endpoint::Switch(switch)) if end == nic => switch,
            (Endpoint::Switch(switch), Endpoint::Nic(end)) if end == nic => switch,
            _ => return None,
        };
        (topology.switch(other)?.role == SwitchRole::Leaf).then_some((id, other))
    })
}

/// The NICs `allocation`'s ranks send through, each with its GPU: the
/// NIC a rank was assigned, or for a rank without one every NIC on
/// its GPU's PCIe switch. Only what `topology` has.
fn rank_nics(topology: &Topology, allocation: &Allocation) -> BTreeMap<NicId, GpuId> {
    let mut nics = BTreeMap::new();
    for rank in allocation.ranks() {
        if topology.gpu(rank.gpu).is_none() {
            continue;
        }
        match rank.nic {
            Some(nic) if topology.nic(nic).is_some() => {
                nics.entry(nic).or_insert(rank.gpu);
            }
            Some(_) => {}
            None => {
                for nic in topology.nics_of(rank.gpu) {
                    nics.entry(*nic).or_insert(rank.gpu);
                }
            }
        }
    }
    nics
}

/// How many links each switch is from `from`, over the topology's
/// links between switches; `u32::MAX` for one that cannot be reached.
fn distances(topology: &Topology, neighbours: &[Vec<SwitchId>], from: SwitchId) -> Vec<u32> {
    let mut distance = vec![u32::MAX; topology.switch_count()];
    let mut queue = VecDeque::from([from]);
    if let Some(start) = distance.get_mut(from.get() as usize) {
        *start = 0;
    }
    while let Some(at) = queue.pop_front() {
        let here = distance[at.get() as usize];
        for next in &neighbours[at.get() as usize] {
            let there = &mut distance[next.get() as usize];
            if *there == u32::MAX {
                *there = here + 1;
                queue.push_back(*next);
            }
        }
    }
    distance
}

/// The links of `topology` that `allocation` crosses, by ID. See
/// [the module documentation](self#the-links-an-allocation-crosses).
///
/// Takes time proportional to the links between switches for every
/// pair of leaf switches the allocation's NICs are cabled to.
#[must_use]
pub fn crossed_links(topology: &Topology, allocation: &Allocation) -> BTreeSet<LinkId> {
    let mut crossed: BTreeSet<LinkId> = allocation
        .bandwidth()
        .iter()
        .map(|reserved| reserved.link())
        .filter(|link| topology.link(*link).is_some())
        .collect();
    let mut leaves: BTreeSet<SwitchId> = BTreeSet::new();
    for nic in rank_nics(topology, allocation).keys() {
        if let Some((link, leaf)) = leaf_of(topology, *nic) {
            crossed.insert(link);
            leaves.insert(leaf);
        }
    }
    if leaves.len() < 2 {
        return crossed;
    }
    // The fabric: the topology's links between switches.
    let fabric: Vec<(LinkId, SwitchId, SwitchId)> = topology
        .links()
        .filter_map(|link| switch_ends(link).map(|(a, b)| (link.id(), a, b)))
        .collect();
    let mut neighbours = vec![Vec::new(); topology.switch_count()];
    for (_, a, b) in &fabric {
        neighbours[a.get() as usize].push(*b);
        neighbours[b.get() as usize].push(*a);
    }
    let from: BTreeMap<SwitchId, Vec<u32>> = leaves
        .iter()
        .map(|leaf| (*leaf, distances(topology, &neighbours, *leaf)))
        .collect();
    let leaves: Vec<SwitchId> = leaves.into_iter().collect();
    for (place, a) in leaves.iter().enumerate() {
        for b in &leaves[place + 1..] {
            // How far apart the two are is the topology's to say.
            let Some(apart) = topology.leaf_distance(*a, *b) else {
                continue;
            };
            let (from_a, from_b) = (&from[a], &from[b]);
            let on_path = |u: SwitchId, v: SwitchId| {
                let (to_u, to_v) = (from_a[u.get() as usize], from_b[v.get() as usize]);
                to_u != u32::MAX
                    && to_v != u32::MAX
                    && u64::from(to_u) + 1 + u64::from(to_v) == u64::from(apart)
            };
            for (link, u, v) in &fabric {
                if on_path(*u, *v) || on_path(*v, *u) {
                    crossed.insert(*link);
                }
            }
        }
    }
    crossed
}

// ---------------------------------------------------------------------
// The topology
// ---------------------------------------------------------------------

/// The NVLink domain each node is in, by the node's ID.
fn nvlink_of_nodes(topology: &Topology) -> Vec<Option<DomainId>> {
    topology
        .nodes()
        .map(|node| topology.ancestor(node.domain(), TopologyLevel::NvlinkDomain))
        .collect()
}

/// What is known of the drawing as it is written.
struct Drawing<'a> {
    topology: &'a Topology,
    level: DotLevel,
    health: Option<&'a HealthView>,
    /// The domains that are clusters.
    shown: Vec<bool>,
    /// The domains with something to show under them.
    holds: Vec<bool>,
    /// The switches drawn in each domain's cluster; those of no
    /// cluster under `None`.
    switches: BTreeMap<Option<DomainId>, Vec<SwitchId>>,
    /// The highlighted allocation's GPUs in each NVLink domain.
    picked: BTreeMap<DomainId, u32>,
    workload: Option<String>,
    out: String,
}

impl Drawing<'_> {
    fn line(&mut self, depth: usize, text: &str) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn switch(&mut self, depth: usize, id: SwitchId) {
        let Some(switch) = self.topology.switch(id) else {
            return;
        };
        let mut label = format!("{} {id}", role(switch.role));
        if let Some(plane) = switch.plane {
            let _ = write!(label, "\nplane {plane}");
        }
        let mut pairs = Vec::new();
        if let Some(health) = self.health {
            let state = health.switch(id).0;
            if let (Some(word), Some(style)) = (health_word(state), health_style(state)) {
                let _ = write!(label, "\n{word}");
                pairs.push(("style", quoted(style)));
            }
        }
        pairs.insert(0, ("label", quoted(&label)));
        let text = format!("{}{};", dot_id(&format!("sw{id}")), attributes(&pairs));
        self.line(depth, &text);
    }

    /// The GPUs of `domain` that are to be avoided and that are
    /// excluded, if health is drawn.
    fn unwell(&self, gpus: &[GpuId]) -> (u32, u32) {
        let Some(health) = self.health else {
            return (0, 0);
        };
        let (mut avoid, mut excluded) = (0, 0);
        for gpu in gpus {
            match health.gpu(*gpu).0 {
                Placeability::Placeable => {}
                Placeability::Avoid => avoid += 1,
                Placeability::Excluded => excluded += 1,
            }
        }
        (avoid, excluded)
    }

    /// The label and the attributes of the box of some GPUs: an
    /// NVLink domain, or a node.
    fn gpu_box(&self, name: &str, gpus: &[GpuId], picked: u32) -> Vec<(&'static str, String)> {
        let mut models: BTreeMap<String, u32> = BTreeMap::new();
        for gpu in gpus {
            if let Some(found) = self.topology.gpu(*gpu) {
                *models.entry(found.spec.model().to_string()).or_default() += 1;
            }
        }
        let mut label = name.to_owned();
        for (model, count) in &models {
            let _ = write!(label, "\n{count}x {model}");
        }
        let (avoid, excluded) = self.unwell(gpus);
        if avoid > 0 {
            let _ = write!(label, "\n{avoid} degraded");
        }
        if excluded > 0 {
            let _ = write!(label, "\n{excluded} excluded");
        }
        let mut styles = Vec::new();
        if excluded as usize == gpus.len() && excluded > 0 {
            styles.push("dotted");
        } else if avoid + excluded > 0 {
            styles.push("dashed");
        }
        let mut pairs = Vec::new();
        if picked > 0 {
            if let Some(workload) = &self.workload {
                let _ = write!(label, "\n[{workload}: {picked} GPUs]");
            }
            styles.push("filled");
            pairs.push(("fillcolor", quoted(HIGHLIGHT_FILL)));
        }
        pairs.insert(0, ("label", quoted(&label)));
        if !styles.is_empty() {
            pairs.push(("style", quoted(&styles.join(","))));
        }
        pairs
    }

    fn node(&mut self, depth: usize, id: NodeId) {
        let Some(node) = self.topology.node(id) else {
            return;
        };
        let name = self
            .topology
            .domain(node.domain())
            .map_or_else(|| format!("node {id}"), |domain| domain.name().to_owned());
        self.line(
            depth,
            &format!("subgraph {} {{", dot_id(&format!("cluster_n{id}"))),
        );
        self.line(depth + 1, &format!("label={};", quoted(&name)));
        let pairs = self.gpu_box(&format!("node {id}"), node.gpus(), 0);
        let text = format!("{}{};", dot_id(&format!("gpus{id}")), attributes(&pairs));
        self.line(depth + 1, &text);
        for nic in node.nics() {
            let Some(found) = self.topology.nic(*nic) else {
                continue;
            };
            let mut label = format!("nic {nic}\nrail {} plane {}", found.rail(), found.plane());
            let mut pairs = Vec::new();
            if let Some(health) = self.health {
                let state = health.nic(*nic).0;
                if let (Some(word), Some(style)) = (health_word(state), health_style(state)) {
                    let _ = write!(label, "\n{word}");
                    pairs.push(("style", quoted(style)));
                }
            }
            pairs.insert(0, ("label", quoted(&label)));
            pairs.insert(1, ("shape", "ellipse".to_owned()));
            let text = format!("{}{};", dot_id(&format!("nic{nic}")), attributes(&pairs));
            self.line(depth + 1, &text);
        }
        self.line(depth, "}");
    }

    /// Writes `domain` and what is under it.
    fn domain(&mut self, depth: usize, id: DomainId) {
        let index = id.get() as usize;
        if !self.holds[index] {
            return;
        }
        let Some(domain) = self.topology.domain(id) else {
            return;
        };
        let (level, name) = (domain.level(), domain.name().to_owned());
        let shown = self.shown[index];
        let inner = if shown { depth + 1 } else { depth };
        if shown {
            self.line(
                depth,
                &format!("subgraph {} {{", dot_id(&format!("cluster_d{id}"))),
            );
            self.line(inner, &format!("label={};", quoted(&name)));
        }
        for switch in self.switches.get(&Some(id)).cloned().unwrap_or_default() {
            self.switch(inner, switch);
        }
        if level == TopologyLevel::NvlinkDomain {
            let picked = self.picked.get(&id).copied().unwrap_or(0);
            match self.level {
                DotLevel::Switches => {}
                DotLevel::Domains => {
                    let pairs = self.gpu_box(&name, self.topology.gpus_in(id), picked);
                    let text = format!("{}{};", dot_id(&format!("nvl{id}")), attributes(&pairs));
                    self.line(inner, &text);
                }
                DotLevel::Full => {
                    if picked > 0 {
                        self.line(inner, "style=\"filled\";");
                        self.line(inner, &format!("fillcolor={};", quoted(HIGHLIGHT_FILL)));
                        if let Some(workload) = self.workload.clone() {
                            let label = format!("{name}\n[{workload}: {picked} GPUs]");
                            self.line(inner, &format!("label={};", quoted(&label)));
                        }
                    }
                    for node in self.topology.nodes_in(id).to_vec() {
                        self.node(inner, node);
                    }
                }
            }
        } else {
            for child in self.topology.children(id).to_vec() {
                self.domain(inner, child);
            }
        }
        if shown {
            self.line(depth, "}");
        }
    }
}

/// An edge of the drawing: one link, or all the NIC links between an
/// NVLink domain and a switch.
#[derive(Default)]
struct Edge {
    links: u32,
    mbps: u64,
    /// The oversubscription of the links, if they all have the same.
    ratio: Option<u32>,
    mixed: bool,
    crossed: bool,
    worst: Option<Placeability>,
    unwell: u32,
}

impl Edge {
    fn add(&mut self, link: &Link, crossed: bool, health: Option<Placeability>) {
        if self.links == 0 {
            self.ratio = Some(link.oversubscription_bp());
        } else if self.ratio != Some(link.oversubscription_bp()) {
            self.mixed = true;
        }
        self.links += 1;
        self.mbps = self.mbps.saturating_add(link.bandwidth_mbps());
        self.crossed |= crossed;
        if let Some(state) = health {
            if state != Placeability::Placeable {
                self.unwell += 1;
            }
            self.worst = Some(self.worst.map_or(state, |worst| worst.max(state)));
        }
    }

    /// The edge's attributes: what it carries, and how it is drawn.
    fn attributes(&self) -> String {
        let mut label = if self.links > 1 {
            // All of them carry the same in every topology a generator
            // makes; the sum is what the edge carries either way.
            format!("{}x = {}", self.links, bandwidth(self.mbps))
        } else {
            bandwidth(self.mbps)
        };
        if !self.mixed {
            if let Some(ratio) = self.ratio.and_then(oversubscription) {
                label.push(' ');
                label.push_str(&ratio);
            }
        }
        let mut styles = Vec::new();
        if let Some(worst) = self.worst {
            if let (Some(word), Some(style)) = (health_word(worst), health_style(worst)) {
                if self.links > 1 {
                    let _ = write!(label, "\n{} {word}", self.unwell);
                } else {
                    let _ = write!(label, "\n{word}");
                }
                styles.push(style);
            }
        }
        let mut pairs = vec![("label", quoted(&label))];
        if self.crossed {
            styles.insert(0, "bold");
            pairs.push(("penwidth", "3".to_owned()));
        }
        if !styles.is_empty() {
            pairs.push(("style", quoted(&styles.join(","))));
        }
        attributes(&pairs)
    }
}

/// `topology` as a Graphviz graph, as `opts` say. See the
/// [module documentation](self).
///
/// # Errors
///
/// [`VizError::Export`] if `opts` ask for [`DotLevel::Full`] of a
/// cluster with more GPUs than
/// [`max_full_gpus`](DotOpts::max_full_gpus): the message names the
/// limit and the cluster's size.
pub fn topology_dot(topology: &Topology, opts: &DotOpts<'_>) -> Result<String> {
    let gpus = topology.gpu_count();
    if opts.level == DotLevel::Full && gpus > opts.max_full_gpus as usize {
        return Err(VizError::Export(format!(
            "the Full level draws every node and NIC, and is for clusters of at most {} GPUs \
             (max_full_gpus); this one has {gpus}. Use the Domains level, or raise the limit",
            opts.max_full_gpus
        )));
    }
    let level = opts.level;
    let health = opts.health.filter(|_| opts.include_health);

    // Which domains are clusters: the fabric's own levels, and below
    // them as far as the level draws.
    let shows = |domain_level: TopologyLevel| match domain_level {
        TopologyLevel::Plane | TopologyLevel::SpineGroup | TopologyLevel::Leaf => true,
        TopologyLevel::NvlinkDomain => level != DotLevel::Switches,
        _ => false,
    };
    let root = topology.root();
    let mut shown = vec![false; topology.domain_count()];
    for domain in topology.domains() {
        shown[domain.id().get() as usize] = domain.id() != root && shows(domain.level());
    }
    // Each switch is drawn in the nearest cluster at or above its
    // domain; and a domain holds something if a switch or — below the
    // Switches level — an NVLink domain is at or under it.
    let mut holds = vec![false; topology.domain_count()];
    let mut mark = |from: DomainId| {
        let mut at = Some(from);
        while let Some(id) = at {
            let index = id.get() as usize;
            if holds[index] {
                break;
            }
            holds[index] = true;
            at = topology.domain(id).and_then(|domain| domain.parent());
        }
    };
    let mut switches: BTreeMap<Option<DomainId>, Vec<SwitchId>> = BTreeMap::new();
    for switch in topology.switches() {
        let mut home = Some(switch.domain);
        while let Some(id) = home {
            let Some(domain) = topology.domain(id) else {
                home = None;
                break;
            };
            // Nothing is drawn below an NVLink domain but at Full.
            let below = domain.level() > TopologyLevel::NvlinkDomain;
            if (shown[id.get() as usize] || id == root) && !below {
                break;
            }
            home = domain.parent();
        }
        let home = home.filter(|id| *id != root);
        if let Some(id) = home {
            mark(id);
        }
        switches.entry(home).or_default().push(switch.id);
    }
    for list in switches.values_mut() {
        list.sort_unstable();
    }
    if level != DotLevel::Switches {
        for domain in topology.domains_at(TopologyLevel::NvlinkDomain) {
            mark(*domain);
        }
    }

    // The allocation to pick out.
    let mut picked: BTreeMap<DomainId, u32> = BTreeMap::new();
    let mut crossed = BTreeSet::new();
    if let Some(highlight) = &opts.highlight {
        for gpu in highlight.allocation.gpus() {
            if let Some(found) = topology.gpu(gpu) {
                *picked.entry(found.nvlink_domain).or_default() += 1;
            }
        }
        if highlight.crossed_links {
            crossed = crossed_links(topology, highlight.allocation);
        }
    }

    let mut drawing = Drawing {
        topology,
        level,
        health,
        shown,
        holds,
        switches,
        picked,
        workload: opts
            .highlight
            .map(|highlight| highlight.allocation.workload().to_string()),
        out: String::new(),
    };
    drawing.line(0, "graph topology {");
    drawing.line(
        1,
        "graph [fontname=\"Helvetica\", fontsize=11, compound=true];",
    );
    drawing.line(1, "node [fontname=\"Helvetica\", fontsize=11, shape=box];");
    drawing.line(1, "edge [fontname=\"Helvetica\", fontsize=11];");
    for switch in drawing.switches.get(&None).cloned().unwrap_or_default() {
        drawing.switch(1, switch);
    }
    drawing.holds[root.get() as usize] = true;
    drawing.domain(1, root);

    // The edges. Each end of a link is the graph node that stands for
    // it at this level; a link with an end that is not drawn is not.
    let nvlink_of = nvlink_of_nodes(topology);
    // An end is its tier — a core switch first, then spines, leaves,
    // and what hangs under them — its kind and its number: the tier
    // first, so that every edge runs from the wider to the narrower
    // and `dot` puts the spines above the leaves.
    type End = (u8, u8, u32);
    let end = |endpoint: Endpoint| -> Option<End> {
        let of_node = |node: NodeId| match level {
            DotLevel::Domains => nvlink_of
                .get(node.get() as usize)
                .copied()
                .flatten()
                .map(|domain| (4, 1, domain.get())),
            DotLevel::Switches | DotLevel::Full => None,
        };
        match endpoint {
            Endpoint::Switch(switch) => {
                let tier = match topology.switch(switch)?.role {
                    SwitchRole::Core => 0,
                    SwitchRole::Spine => 1,
                    SwitchRole::Leaf => 2,
                    SwitchRole::NvSwitch => 3,
                };
                Some((tier, 0, switch.get()))
            }
            Endpoint::Nic(nic) if level == DotLevel::Full => Some((5, 2, nic.get())),
            Endpoint::Nic(nic) => of_node(topology.nic(nic)?.node()),
            Endpoint::Gpu(gpu) if level == DotLevel::Full => {
                Some((6, 3, topology.gpu(gpu)?.node.get()))
            }
            Endpoint::Gpu(gpu) => of_node(topology.gpu(gpu)?.node),
        }
    };
    let name = |(_, kind, id): End| {
        let prefix = match kind {
            0 => "sw",
            1 => "nvl",
            2 => "nic",
            _ => "gpus",
        };
        dot_id(&format!("{prefix}{id}"))
    };
    let mut edges: BTreeMap<(End, End, Option<LinkId>), Edge> = BTreeMap::new();
    let mut links: Vec<&Link> = topology.links().collect();
    links.sort_unstable_by_key(|link| link.id());
    for link in links {
        let (Some(a), Some(b)) = (end(link.a()), end(link.b())) else {
            continue;
        };
        if a == b {
            continue;
        }
        let (a, b) = (a.min(b), a.max(b));
        // Links between switches are drawn one by one; the NIC links
        // between an NVLink domain and a switch as one edge.
        let gathered = level == DotLevel::Domains && (a.1 != 0 || b.1 != 0);
        let key = (a, b, (!gathered).then_some(link.id()));
        let state = drawing.health.map(|health| health.link(link.id()).0);
        edges
            .entry(key)
            .or_default()
            .add(link, crossed.contains(&link.id()), state);
    }
    for ((a, b, _), edge) in &edges {
        let text = format!("{} -- {}{};", name(*a), name(*b), edge.attributes());
        drawing.line(1, &text);
    }
    drawing.line(0, "}");
    Ok(drawing.out)
}

// ---------------------------------------------------------------------
// A placement
// ---------------------------------------------------------------------

/// The part of `topology` that `allocation` uses, as a Graphviz
/// graph: the smallest that holds its GPUs, the NICs its ranks send
/// through, the leaf switches those are cabled to, and every link
/// between switches — with the switches at its ends — on the shortest
/// paths between those leaves. See the
/// [module documentation](self#the-links-an-allocation-crosses) for
/// where the paths come from.
///
/// A GPU is labelled with its rank and its role, a hot spare with
/// `spare`. The edge from a GPU to its rank's NIC is no link of the
/// fabric: it says that the rank sends through that NIC, and whether
/// the two are on one PCIe switch. What `topology` does not have is
/// left out.
#[must_use]
pub fn placement_dot(topology: &Topology, allocation: &Allocation) -> String {
    let nics = rank_nics(topology, allocation);
    let crossed = crossed_links(topology, allocation);

    // The GPUs, node by node within their NVLink domains.
    let mut labels: BTreeMap<GpuId, String> = BTreeMap::new();
    for rank in allocation.ranks() {
        labels.insert(
            rank.gpu,
            format!("gpu {}\nrank {} {}", rank.gpu, rank.rank, rank.role),
        );
    }
    for spare in allocation.spares() {
        labels.insert(*spare, format!("gpu {spare}\nspare"));
    }
    type OnNode = (Vec<GpuId>, Vec<NicId>);
    let mut placed: BTreeMap<DomainId, BTreeMap<NodeId, OnNode>> = BTreeMap::new();
    for gpu in labels.keys() {
        if let Some(found) = topology.gpu(*gpu) {
            let node = placed
                .entry(found.nvlink_domain)
                .or_default()
                .entry(found.node)
                .or_default();
            node.0.push(*gpu);
        }
    }
    for nic in nics.keys() {
        let Some(found) = topology.nic(*nic) else {
            continue;
        };
        let domain = topology
            .node(found.node())
            .and_then(|node| topology.ancestor(node.domain(), TopologyLevel::NvlinkDomain));
        if let Some(domain) = domain {
            let node = placed
                .entry(domain)
                .or_default()
                .entry(found.node())
                .or_default();
            node.1.push(*nic);
        }
    }

    let mut out = String::new();
    let mut line = |depth: usize, text: &str| {
        for _ in 0..depth {
            out.push_str("  ");
        }
        out.push_str(text);
        out.push('\n');
    };
    line(0, "graph placement {");
    let counted = |count: usize, one: &str| {
        if count == 1 {
            format!("1 {one}")
        } else {
            format!("{count} {one}s")
        }
    };
    let title = format!(
        "{} ({}): {}, {}",
        allocation.workload(),
        allocation.id(),
        counted(allocation.ranks().len(), "rank"),
        counted(allocation.spares().len(), "spare")
    );
    line(
        1,
        &format!(
            "graph [fontname=\"Helvetica\", fontsize=11, labelloc=t, label={}];",
            quoted(&title)
        ),
    );
    line(1, "node [fontname=\"Helvetica\", fontsize=11, shape=box];");
    line(1, "edge [fontname=\"Helvetica\", fontsize=11];");
    for (domain, nodes) in &placed {
        let name = topology
            .domain(*domain)
            .map_or_else(String::new, |found| found.name().to_owned());
        line(
            1,
            &format!("subgraph {} {{", dot_id(&format!("cluster_d{domain}"))),
        );
        line(2, &format!("label={};", quoted(&name)));
        for (node, (gpus, node_nics)) in nodes {
            let name = topology
                .node(*node)
                .and_then(|found| topology.domain(found.domain()))
                .map_or_else(|| format!("node {node}"), |found| found.name().to_owned());
            line(
                2,
                &format!("subgraph {} {{", dot_id(&format!("cluster_n{node}"))),
            );
            line(3, &format!("label={};", quoted(&name)));
            for gpu in gpus {
                let pairs = [("label", quoted(&labels[gpu]))];
                line(
                    3,
                    &format!("{}{};", dot_id(&format!("gpu{gpu}")), attributes(&pairs)),
                );
            }
            for nic in node_nics {
                let Some(found) = topology.nic(*nic) else {
                    continue;
                };
                let label = format!("nic {nic}\nrail {} plane {}", found.rail(), found.plane());
                let pairs = [("label", quoted(&label)), ("shape", "ellipse".to_owned())];
                line(
                    3,
                    &format!("{}{};", dot_id(&format!("nic{nic}")), attributes(&pairs)),
                );
            }
            line(2, "}");
        }
        line(1, "}");
    }

    // The switches at the ends of the links that are crossed.
    let mut switches: BTreeSet<SwitchId> = BTreeSet::new();
    for id in &crossed {
        if let Some(link) = topology.link(*id) {
            for endpoint in [link.a(), link.b()] {
                if let Endpoint::Switch(switch) = endpoint {
                    switches.insert(switch);
                }
            }
        }
    }
    for id in &switches {
        let Some(switch) = topology.switch(*id) else {
            continue;
        };
        let mut label = format!("{} {id}", role(switch.role));
        if let Some(plane) = switch.plane {
            let _ = write!(label, "\nplane {plane}");
        }
        let pairs = [("label", quoted(&label))];
        line(
            1,
            &format!("{}{};", dot_id(&format!("sw{id}")), attributes(&pairs)),
        );
    }

    // Each rank's GPU to its NIC, and then the links.
    for rank in allocation.ranks() {
        let (Some(nic), Some(gpu)) = (rank.nic, topology.gpu(rank.gpu)) else {
            continue;
        };
        let Some(found) = topology.nic(nic) else {
            continue;
        };
        let how = if found.pcie_switch() == gpu.pcie_switch {
            "same PCIe switch"
        } else {
            "another PCIe switch"
        };
        let pairs = [("label", quoted(how))];
        line(
            1,
            &format!(
                "{} -- {}{};",
                dot_id(&format!("nic{nic}")),
                dot_id(&format!("gpu{}", rank.gpu)),
                attributes(&pairs)
            ),
        );
    }
    // An end by its tier and its ID: the wider end of a link first,
    // so that `dot` puts the spines above the leaves and the leaves
    // above the NICs.
    let name = |endpoint: Endpoint| match endpoint {
        Endpoint::Switch(switch) => {
            let tier = match topology.switch(switch)?.role {
                SwitchRole::Core => 0,
                SwitchRole::Spine => 1,
                SwitchRole::Leaf => 2,
                SwitchRole::NvSwitch => 3,
            };
            Some((tier, dot_id(&format!("sw{switch}"))))
        }
        Endpoint::Nic(nic) => nics
            .contains_key(&nic)
            .then(|| (4, dot_id(&format!("nic{nic}")))),
        Endpoint::Gpu(gpu) => labels
            .contains_key(&gpu)
            .then(|| (5, dot_id(&format!("gpu{gpu}")))),
    };
    for id in &crossed {
        let Some(link) = topology.link(*id) else {
            continue;
        };
        let (Some(a), Some(b)) = (name(link.a()), name(link.b())) else {
            continue;
        };
        let ((_, a), (_, b)) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        let pairs = [("label", quoted(&link_label(link)))];
        line(1, &format!("{a} -- {b}{};", attributes(&pairs)));
    }
    line(0, "}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_string_cannot_break_out_of_its_quotes() {
        assert_eq!(quoted("plain"), "\"plain\"");
        assert_eq!(quoted("a\"b"), "\"a\\\"b\"");
        assert_eq!(quoted("a\\"), "\"a\\\\\"");
        assert_eq!(quoted("two\nlines"), "\"two\\nlines\"");
        assert_eq!(quoted("bell\u{7}"), "\"bell\"");
        // Whatever is in it, the quotes that are not escaped are the
        // two at its ends.
        for text in ["\"", "\\\"", "\\\\\"", "a\"];b[x=\"", "\\"] {
            let made = quoted(text);
            let inner = &made[1..made.len() - 1];
            let mut escaped = false;
            for c in inner.chars() {
                assert!(escaped || c != '"', "{made}");
                escaped = !escaped && c == '\\';
            }
            assert!(!escaped, "{made} ends in a lone backslash");
        }
    }

    #[test]
    fn an_id_is_plain_or_quoted() {
        for plain in ["sw0", "cluster_d12", "_x", "A9"] {
            assert_eq!(dot_id(plain), plain);
        }
        for odd in [
            "9lives",
            "a-b",
            "a b",
            "su0/rack3",
            "",
            "é",
            "node",
            "Graph",
            "a\"b",
        ] {
            let made = dot_id(odd);
            assert!(made.starts_with('"') && made.ends_with('"'), "{made}");
        }
    }

    #[test]
    fn a_link_says_its_bandwidth_and_its_oversubscription() {
        assert_eq!(bandwidth(400_000), "400G");
        assert_eq!(bandwidth(2_500), "2500M");
        assert_eq!(bandwidth(100), "100M");
        assert_eq!(oversubscription(10_000), None);
        assert_eq!(oversubscription(9_000), None);
        assert_eq!(oversubscription(20_000).as_deref(), Some("2:1"));
        assert_eq!(oversubscription(15_000).as_deref(), Some("1.5:1"));
        assert_eq!(oversubscription(12_345).as_deref(), Some("1.2345:1"));
        assert_eq!(oversubscription(30_500).as_deref(), Some("3.05:1"));
    }
}
