//! Golden files: what a piece of code produced when it was last looked
//! at, kept beside the tests and compared with what it produces now.
//!
//! | Item | What it does |
//! | --- | --- |
//! | [`Golden`] | One golden file, `{dir}/{name}.golden`: compares text or canonical JSON with it, shows a line diff where they differ, and writes it anew when asked. |
//! | [`line_diff`] | The diff: the lines that went and the lines that came, by the longest common subsequence. |
//! | [`render_placement`] | An allocation as a map a person can read: a line for each NVLink domain, a cell for each GPU. |
//! | [`golden_scenarios`] | A catalogue of placements worth pinning: a fixture, a state, a workload. |
//! | [`run_placement_goldens`] | Runs the catalogue through the placers and holds each result to its golden file. |
//!
//! # Updating
//!
//! A golden file is never written by a test that merely runs. Set
//! [`UPDATE_ENV`] to `1` and the comparison writes the file instead:
//!
//! ```text
//! UPDATE_GOLDEN=1 cargo test -p topsched-testkit --test golden_placement
//! git diff simulation/topsched-testkit/tests/golden
//! ```
//!
//! The diff of the golden files is then the change to review.
//!
//! ```
//! use topsched_testkit::golden::Golden;
//!
//! let dir = std::env::temp_dir().join("topsched-testkit-golden-doc");
//! let golden = Golden::new(&dir, "squares").updating(true);
//! golden.assert_eq_json(&[1, 4, 9]);
//! // The file is there now, and what it holds is compared.
//! let golden = golden.updating(false);
//! golden.assert_eq_json(&[1, 4, 9]);
//! assert!(golden.check_json(&[1, 4, 10]).is_err());
//! # std::fs::remove_dir_all(&dir).unwrap();
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use topsched_core::cycle::PolicyConfig;
use topsched_core::index::{ClusterSnapshot, Delta, DeltaBatch};
use topsched_core::placement::{
    plan_workload, Candidate, GangPlacement, PlacementOutcome, Placer, ReplicaPlacer, Weights,
    WorkloadPlan,
};
use topsched_model::allocation::{
    Allocation, AllocationState, BandwidthReservation, PartitionClaim, RankAssignment,
};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, Preferences, SparePolicy,
};
use topsched_model::gpu::GpuSlice;
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, RiskScore};
use topsched_model::ids::{
    AllocationId, Attempt, DomainId, DurationMs, Epoch, GpuId, LinkId, NodeId, PlaneId, RailId,
    Revision, Timestamp, WorkloadId,
};
use topsched_model::reasons::ReasonTrail;
use topsched_model::shape::ParallelismShape;
use topsched_model::topology::{TopologyLevel, NO_OVERSUBSCRIPTION_BP};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_topology::Topology;

use crate::fixtures::{self, FixtureFacts, SnapshotFixture};
use crate::gen::workload::comm_profile_for;
use crate::invariants::determinism::canonical_json;
use crate::{Result, TestkitError};

/// The environment variable that, set to `1`, makes a comparison with
/// a golden file write the file instead.
pub const UPDATE_ENV: &str = "UPDATE_GOLDEN";

/// The extension of a golden file.
pub const GOLDEN_EXTENSION: &str = "golden";

// ---------------------------------------------------------------------
// Golden files
// ---------------------------------------------------------------------

/// What a comparison with a golden file came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GoldenOutcome {
    /// The file holds what was produced.
    Matched,
    /// The file was written, or written anew: [`UPDATE_ENV`] is set.
    Written,
}

/// One golden file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Golden {
    path: PathBuf,
    update: bool,
}

impl Golden {
    /// The golden file `{dir}/{name}.golden`. It is written instead of
    /// compared if [`UPDATE_ENV`] is `1` in the environment.
    #[must_use]
    pub fn new(dir: &Path, name: &str) -> Self {
        let update = std::env::var(UPDATE_ENV).is_ok_and(|value| update_asked(&value));
        Self {
            path: dir.join(format!("{name}.{GOLDEN_EXTENSION}")),
            update,
        }
    }

    /// The golden file, written instead of compared if `update` is
    /// set, whatever the environment says.
    #[must_use]
    pub fn updating(mut self, update: bool) -> Self {
        self.update = update;
        self
    }

    /// Where the file is.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether a comparison writes the file.
    #[must_use]
    pub fn is_updating(&self) -> bool {
        self.update
    }

    /// Compares `text` with the file, or writes it if the file is being
    /// updated. Text and file are compared line by line: how the lines
    /// end, and how many empty lines end the text, is not looked at.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Golden`] if the file is missing — with how to
    /// make it — or cannot be read or written, or differs from `text`:
    /// then with a [`line_diff`] of the two.
    pub fn check_text(&self, text: &str) -> Result<GoldenOutcome> {
        let produced = normalise(text);
        let at = self.path.display();
        if self.update {
            let unchanged = std::fs::read_to_string(&self.path).is_ok_and(|held| held == produced);
            if !unchanged {
                if let Some(dir) = self.path.parent() {
                    std::fs::create_dir_all(dir)
                        .map_err(|error| TestkitError::Golden(format!("{at}: {error}")))?;
                }
                std::fs::write(&self.path, &produced)
                    .map_err(|error| TestkitError::Golden(format!("{at}: {error}")))?;
            }
            return Ok(GoldenOutcome::Written);
        }
        let held = match std::fs::read_to_string(&self.path) {
            Ok(held) => normalise(&held),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(TestkitError::Golden(format!(
                    "{at} does not exist. Run the test once with {UPDATE_ENV}=1 to write it, \
                     look at what was written, and commit it. What would be written:\n{produced}"
                )));
            }
            Err(error) => return Err(TestkitError::Golden(format!("{at}: {error}"))),
        };
        if held == produced {
            return Ok(GoldenOutcome::Matched);
        }
        Err(TestkitError::Golden(format!(
            "{at} differs from what was produced ('-' the file, '+' produced):\n{}\nIf the \
             change is meant, run the test with {UPDATE_ENV}=1 and commit the file.",
            line_diff(&held, &produced)
        )))
    }

    /// Compares `value`, as [`pretty_json`] writes it, with the file.
    ///
    /// # Errors
    ///
    /// As [`check_text`](Self::check_text).
    ///
    /// # Panics
    ///
    /// If `value` cannot be written as JSON.
    #[track_caller]
    pub fn check_json<T: Serialize + ?Sized>(&self, value: &T) -> Result<GoldenOutcome> {
        self.check_text(&pretty_json(value))
    }

    /// Holds `text` to the file: see [`check_text`](Self::check_text).
    ///
    /// # Panics
    ///
    /// If the file is missing, cannot be read or differs; the message
    /// shows the diff, or says how to write the file.
    #[track_caller]
    pub fn assert_eq_text(&self, text: &str) {
        if let Err(error) = self.check_text(text) {
            panic!("{error}");
        }
    }

    /// Holds `value` to the file, as canonical JSON, pretty-printed:
    /// see [`check_json`](Self::check_json).
    ///
    /// # Panics
    ///
    /// If the file is missing, cannot be read or differs, or `value`
    /// cannot be written as JSON.
    #[track_caller]
    pub fn assert_eq_json<T: Serialize + ?Sized>(&self, value: &T) {
        if let Err(error) = self.check_json(value) {
            panic!("{error}");
        }
    }
}

/// Whether a value of [`UPDATE_ENV`] asks for an update.
fn update_asked(value: &str) -> bool {
    matches!(value.trim(), "1" | "true")
}

/// `text` as a golden file holds it: lines ending in a line feed, the
/// last one too, and no empty lines after it.
fn normalise(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 1);
    for line in text.lines() {
        out.push_str(line);
        out.push('\n');
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    if out.is_empty() {
        out.push('\n');
    }
    out
}

/// `value` as canonical JSON, pretty-printed: the keys of every object
/// sorted, as [`canonical_json`] sorts them, two spaces to a level, one
/// entry to a line.
///
/// # Panics
///
/// If `value` cannot be written as JSON.
#[must_use]
#[track_caller]
pub fn pretty_json<T: Serialize + ?Sized>(value: &T) -> String {
    let canonical = canonical_json(value);
    let mut out = String::with_capacity(canonical.len() * 2);
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut chars = canonical.chars().peekable();
    let indent = |out: &mut String, depth: usize| {
        out.push('\n');
        out.extend(std::iter::repeat_n("  ", depth));
    };
    while let Some(c) = chars.next() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_string = true;
                out.push(c);
            }
            '{' | '[' => {
                out.push(c);
                // An empty object or array stays on its line.
                let closing = if c == '{' { '}' } else { ']' };
                if chars.peek() == Some(&closing) {
                    out.push(closing);
                    chars.next();
                } else {
                    depth += 1;
                    indent(&mut out, depth);
                }
            }
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                indent(&mut out, depth);
                out.push(c);
            }
            ',' => {
                out.push(c);
                indent(&mut out, depth);
            }
            ':' => out.push_str(": "),
            other => out.push(other),
        }
    }
    out.push('\n');
    out
}

// ---------------------------------------------------------------------
// The diff
// ---------------------------------------------------------------------

/// The lines of context a diff shows around a change.
const CONTEXT: usize = 2;

/// The most cells the table of the longest common subsequence may
/// have. Two texts whose differing middles are larger than this are
/// shown as all of the one and then all of the other.
const MAX_CELLS: usize = 16_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edit {
    Keep,
    Remove,
    Add,
}

/// The edits that turn `old` into `new`, with the fewest lines changed:
/// the lines of a longest common subsequence are kept.
fn edits<'a>(old: &[&'a str], new: &[&'a str]) -> Vec<(Edit, &'a str)> {
    // What the two begin and end with alike needs no table.
    let head = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    let tail = old[head..]
        .iter()
        .rev()
        .zip(new[head..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (a, b) = (&old[head..old.len() - tail], &new[head..new.len() - tail]);

    let mut out: Vec<(Edit, &str)> = old[..head].iter().map(|line| (Edit::Keep, *line)).collect();
    if a.len().saturating_mul(b.len()) > MAX_CELLS {
        out.extend(a.iter().map(|line| (Edit::Remove, *line)));
        out.extend(b.iter().map(|line| (Edit::Add, *line)));
    } else {
        // lcs[i][j]: the length of the longest common subsequence of
        // a[i..] and b[j..].
        let width = b.len() + 1;
        let mut lcs = vec![0_u32; (a.len() + 1) * width];
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                lcs[i * width + j] = if a[i] == b[j] {
                    lcs[(i + 1) * width + j + 1] + 1
                } else {
                    lcs[(i + 1) * width + j].max(lcs[i * width + j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                out.push((Edit::Keep, a[i]));
                i += 1;
                j += 1;
            } else if lcs[(i + 1) * width + j] >= lcs[i * width + j + 1] {
                out.push((Edit::Remove, a[i]));
                i += 1;
            } else {
                out.push((Edit::Add, b[j]));
                j += 1;
            }
        }
        out.extend(a[i..].iter().map(|line| (Edit::Remove, *line)));
        out.extend(b[j..].iter().map(|line| (Edit::Add, *line)));
    }
    out.extend(
        old[old.len() - tail..]
            .iter()
            .map(|line| (Edit::Keep, *line)),
    );
    out
}

/// A line diff of `old` and `new`: the lines only `old` has marked
/// `-`, those only `new` has marked `+`, with two lines of what is
/// around them, each part headed by the line numbers it begins at in
/// the one and in the other. The fewest lines are marked: what is kept
/// is a longest common subsequence of the two.
///
/// Empty if the two have the same lines.
///
/// ```
/// use topsched_testkit::golden::line_diff;
///
/// let diff = line_diff("a\nb\nc\n", "a\nx\nc\n");
/// assert_eq!(diff, "@@ -1 +1 @@\n  a\n- b\n+ x\n  c\n");
/// ```
#[must_use]
pub fn line_diff(old: &str, new: &str) -> String {
    let (old, new): (Vec<&str>, Vec<&str>) = (old.lines().collect(), new.lines().collect());
    let edits = edits(&old, &new);
    // Which lines are shown: the changed, and those within the context
    // of one.
    let mut shown = vec![false; edits.len()];
    for (index, (edit, _)) in edits.iter().enumerate() {
        if *edit != Edit::Keep {
            let from = index.saturating_sub(CONTEXT);
            let to = (index + CONTEXT + 1).min(edits.len());
            shown[from..to].fill(true);
        }
    }
    let mut out = String::new();
    let (mut old_line, mut new_line) = (1_usize, 1_usize);
    let mut in_hunk = false;
    for (index, (edit, line)) in edits.iter().enumerate() {
        if shown[index] {
            if !in_hunk {
                let _ = writeln!(out, "@@ -{old_line} +{new_line} @@");
                in_hunk = true;
            }
            let mark = match edit {
                Edit::Keep => ' ',
                Edit::Remove => '-',
                Edit::Add => '+',
            };
            let _ = writeln!(out, "{mark} {line}");
        } else {
            in_hunk = false;
        }
        match edit {
            Edit::Keep => {
                old_line += 1;
                new_line += 1;
            }
            Edit::Remove => old_line += 1,
            Edit::Add => new_line += 1,
        }
    }
    out
}

// ---------------------------------------------------------------------
// The placement map
// ---------------------------------------------------------------------

/// The names of the domains from below the site down to `domain`,
/// joined by `/`: `su0/rack3`. A domain the topology does not have is
/// `domain/{id}`.
fn domain_path(topology: &Topology, domain: DomainId) -> String {
    let mut names = Vec::new();
    let mut at = Some(domain);
    // A tree of eight levels: the bound only guards against a loop.
    for _ in 0..64 {
        let Some(found) = at.and_then(|id| topology.domain(id)) else {
            break;
        };
        if found.parent().is_some() {
            names.push(found.name().to_owned());
        }
        at = found.parent();
    }
    if names.is_empty() {
        return match topology.domain(domain) {
            Some(found) => found.name().to_owned(),
            None => format!("domain/{domain}"),
        };
    }
    names.reverse();
    names.join("/")
}

/// The name of a host: that of its Node-level domain.
fn node_name(topology: &Topology, node: NodeId) -> String {
    topology
        .node(node)
        .and_then(|found| topology.domain(found.domain()))
        .map_or_else(|| format!("node{node}"), |domain| domain.name().to_owned())
}

/// The runs of a sorted list of rank numbers: `0-3,8-11`.
fn runs(ranks: &[u32]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while index < ranks.len() {
        let mut end = index;
        while end + 1 < ranks.len() && ranks[end + 1] == ranks[end] + 1 {
            end += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if end == index {
            let _ = write!(out, "{}", ranks[index]);
        } else {
            let _ = write!(out, "{}-{}", ranks[index], ranks[end]);
        }
        index = end + 1;
    }
    out
}

/// `allocation` as a map of where it is on `topology`, for a golden
/// file: compact, and readable in a diff.
///
/// One line for each NVLink domain the allocation holds a GPU in, in
/// the order of the domains: the domain's names from below the site
/// down, then each of its hosts the allocation is on, with a cell for
/// every GPU of the host — the number of the rank on it, `s` for a
/// spare, `.` for a GPU the allocation does not hold. Cells and columns
/// are padded, so that the lines of one map line up:
///
/// ```text
/// z0/nvl0  n0[0 1 2 3]
/// z0/nvl1  n1[4 5 6 7]
/// z1/nvl2  n2[8 9 s .]
/// ```
///
/// A line with the ranks of each role set follows if there is more
/// than one, and then the summary, worked out from the topology and
/// the allocation alone:
///
/// ```text
/// ranks 10, spares 1 | hops max 3, 0 pair(s) not joined | leaf domains 2, oversubscribed crossings 2 | rails aligned 10/10 | planes 0
/// ```
///
/// * **hops**: the most switches between two ranks the fabric joins,
///   and how many pairs of ranks it does not join.
/// * **oversubscribed crossings**: none while the ranks are under one
///   leaf domain. Else the leaf domains they are under that have an
///   oversubscribed link out: what goes from one to another crosses it.
/// * **rails aligned**: of the ranks that send through a NIC, those on
///   the rail of the rank in the same place on the allocation's first
///   host — rank for rank, in rank order. `rails none` if no rank has
///   a NIC.
/// * **planes**: the planes of those NICs.
/// * **reserved**: the bandwidth reserved, link by link, if any is.
///
/// A GPU the topology does not have is listed after the map, as it is
/// held.
#[must_use]
pub fn render_placement(topology: &Topology, allocation: &Allocation) -> String {
    // What the allocation holds each GPU as.
    let mut cells: BTreeMap<GpuId, String> = BTreeMap::new();
    for rank in allocation.ranks() {
        cells.insert(rank.gpu, rank.rank.to_string());
    }
    for spare in allocation.spares() {
        cells.insert(*spare, "s".to_owned());
    }
    let width = cells.values().map(String::len).max().unwrap_or(1);

    // The hosts the allocation is on, by NVLink domain.
    let mut domains: BTreeMap<DomainId, BTreeSet<NodeId>> = BTreeMap::new();
    let mut strangers = Vec::new();
    for gpu in cells.keys() {
        match topology.gpu(*gpu) {
            Some(found) => {
                domains
                    .entry(found.nvlink_domain)
                    .or_default()
                    .insert(found.node);
            }
            None => strangers.push(*gpu),
        }
    }
    // A line's label, and a block for each host.
    let lines: Vec<(String, Vec<String>)> = domains
        .iter()
        .map(|(domain, nodes)| {
            let blocks = nodes
                .iter()
                .map(|node| {
                    let gpus = topology.node(*node).map_or(&[][..], |found| found.gpus());
                    let row: Vec<String> = gpus
                        .iter()
                        .filter(|gpu| {
                            topology
                                .gpu(**gpu)
                                .is_some_and(|found| found.nvlink_domain == *domain)
                        })
                        .map(|gpu| {
                            let cell = cells.get(gpu).map_or(".", String::as_str);
                            format!("{cell:>width$}")
                        })
                        .collect();
                    format!("{}[{}]", node_name(topology, *node), row.join(" "))
                })
                .collect();
            (domain_path(topology, *domain), blocks)
        })
        .collect();
    let label_width = lines
        .iter()
        .map(|(label, _)| label.len())
        .max()
        .unwrap_or(0);
    let columns = lines
        .iter()
        .map(|(_, blocks)| blocks.len())
        .max()
        .unwrap_or(0);
    let block_widths: Vec<usize> = (0..columns)
        .map(|column| {
            lines
                .iter()
                .filter_map(|(_, blocks)| blocks.get(column))
                .map(String::len)
                .max()
                .unwrap_or(0)
        })
        .collect();

    let mut out = String::new();
    for (label, blocks) in &lines {
        let mut line = format!("{label:<label_width$}");
        for (block, block_width) in blocks.iter().zip(&block_widths) {
            let _ = write!(line, "  {block:<block_width$}");
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    for gpu in strangers {
        let _ = writeln!(out, "gpu/{gpu} (not in the topology): {}", cells[&gpu]);
    }

    // The role sets, if there is more than one.
    let mut roles: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    for rank in allocation.ranks() {
        roles.entry(rank.role.as_str()).or_default().push(rank.rank);
    }
    if roles.len() > 1 {
        let listed: Vec<String> = roles
            .iter()
            .map(|(role, ranks)| format!("{role} {}", runs(ranks)))
            .collect();
        let _ = writeln!(out, "roles: {}", listed.join(", "));
    }
    out.push_str(&summary(topology, allocation));
    out.push('\n');
    out
}

/// The summary line of [`render_placement`].
fn summary(topology: &Topology, allocation: &Allocation) -> String {
    let ranks: Vec<&RankAssignment> = allocation
        .ranks()
        .iter()
        .filter(|rank| topology.gpu(rank.gpu).is_some())
        .collect();

    // Hops, between every two ranks.
    let (mut most, mut apart) = (0_u8, 0_u64);
    for (index, a) in ranks.iter().enumerate() {
        for b in &ranks[index + 1..] {
            match topology.network_hops(a.gpu, b.gpu) {
                Some(hops) => most = most.max(hops),
                None => apart += 1,
            }
        }
    }

    // The leaf domains the ranks are under, and those of them with an
    // oversubscribed link out.
    let leaves: BTreeSet<DomainId> = ranks
        .iter()
        .filter_map(|rank| topology.gpu_ancestor(rank.gpu, TopologyLevel::Leaf))
        .collect();
    let crossings = if leaves.len() < 2 {
        0
    } else {
        leaves
            .iter()
            .filter(|leaf| {
                topology.uplinks(**leaf).into_iter().any(|link| {
                    topology
                        .link(link)
                        .is_some_and(|found| found.oversubscription_bp() > NO_OVERSUBSCRIPTION_BP)
                })
            })
            .count()
    };

    // The rails, host by host in rank order, against the first host.
    let mut hosts: Vec<(NodeId, Vec<RailId>)> = Vec::new();
    let mut planes: BTreeSet<PlaneId> = BTreeSet::new();
    for rank in &ranks {
        let Some(nic) = rank.nic.and_then(|nic| topology.nic(nic)) else {
            continue;
        };
        planes.insert(nic.plane());
        let node = topology.gpu(rank.gpu).map(|gpu| gpu.node);
        let Some(node) = node else { continue };
        match hosts.iter_mut().find(|(host, _)| *host == node) {
            Some((_, rails)) => rails.push(nic.rail()),
            None => hosts.push((node, vec![nic.rail()])),
        }
    }
    let sending: usize = hosts.iter().map(|(_, rails)| rails.len()).sum();
    let aligned: usize = hosts
        .iter()
        .map(|(_, rails)| {
            rails
                .iter()
                .enumerate()
                .filter(|(place, rail)| hosts[0].1.get(*place) == Some(*rail))
                .count()
        })
        .sum();

    let mut out = format!(
        "ranks {}, spares {} | hops max {most}, {apart} pair(s) not joined | leaf domains {}, \
         oversubscribed crossings {crossings}",
        allocation.ranks().len(),
        allocation.spares().len(),
        leaves.len(),
    );
    if sending == 0 {
        out.push_str(" | rails none");
    } else {
        let planes: Vec<String> = planes.iter().map(ToString::to_string).collect();
        let _ = write!(
            out,
            " | rails aligned {aligned}/{sending} | planes {}",
            planes.join(",")
        );
    }
    if !allocation.bandwidth().is_empty() {
        let reserved: Vec<String> = allocation
            .bandwidth()
            .iter()
            .map(|reserved| format!("link/{} {} Mbps", reserved.link(), reserved.mbps()))
            .collect();
        let _ = write!(out, " | reserved {}", reserved.join(", "));
    }
    out
}

/// The reasons of `trail` as a golden file holds them, one to a line,
/// in the order they were met: the code, where it applies, how often
/// it was met, and the detail.
///
/// ```text
/// NO_NVLINK_DOMAIN_FITS at nvlink-domain pod/nvl0 (x2): a group of 4 GPUs needs ...
/// ```
#[must_use]
pub fn render_reasons(topology: &Topology, trail: &ReasonTrail) -> String {
    let mut out = String::new();
    for reason in trail.reasons() {
        let mut line = reason.code.to_string();
        let level = reason
            .level
            .map(|level| canonical_json(&level).trim_matches('"').to_owned());
        let domain = reason.domain.map(|domain| domain_path(topology, domain));
        match (level, domain) {
            (Some(level), Some(domain)) => {
                let _ = write!(line, " at {level} {domain}");
            }
            (Some(level), None) => {
                let _ = write!(line, " at {level}");
            }
            (None, Some(domain)) => {
                let _ = write!(line, " at {domain}");
            }
            (None, None) => {}
        }
        if reason.count != 1 {
            let _ = write!(line, " (x{})", reason.count);
        }
        if !reason.detail.is_empty() {
            let _ = write!(line, ": {}", reason.detail);
        }
        out.push_str(&line);
        out.push('\n');
    }
    if out.is_empty() {
        out.push_str("(no reasons)\n");
    }
    out
}

// ---------------------------------------------------------------------
// The scenarios
// ---------------------------------------------------------------------

/// A placement worth pinning: a cluster, the state it is in, and a
/// workload to place on it.
#[derive(Clone, Copy, Debug)]
pub struct GoldenScenario {
    /// The scenario's name, and that of its golden file.
    pub name: &'static str,
    /// What it is there to show.
    pub about: &'static str,
    /// The cluster: one of the [fixtures].
    pub fixture: fn() -> (Topology, FixtureFacts),
    /// The state of the cluster: what is put on the empty fixture.
    pub snapshot: fn(SnapshotFixture, &Topology, &FixtureFacts) -> SnapshotFixture,
    /// The workload to place.
    pub workload: fn(&Topology, &FixtureFacts) -> Workload,
}

/// What placing a scenario's workload came to.
#[derive(Clone, Debug)]
pub struct ScenarioOutcome {
    /// The cluster.
    pub topology: Arc<Topology>,
    /// The state the workload was placed on.
    pub snapshot: ClusterSnapshot,
    /// The workload.
    pub workload: Workload,
    /// Where it was placed: a Committed allocation named
    /// `{workload}-golden`. `None` if it was not placed.
    pub allocation: Option<Allocation>,
    /// Why it was not placed. `None` if it was.
    pub pending: Option<ReasonTrail>,
    /// What the golden file holds.
    pub text: String,
}

impl ScenarioOutcome {
    /// The state after the placement: [`snapshot`](Self::snapshot) with
    /// the allocation on it, or as it was if nothing was placed.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] if the state does not take the
    /// allocation: a GPU of it is held already.
    pub fn committed(&self) -> Result<ClusterSnapshot> {
        let Some(allocation) = &self.allocation else {
            return Ok(self.snapshot.clone());
        };
        let batch = DeltaBatch {
            revision: Revision::new(self.snapshot.revision().get() + 1),
            deltas: vec![Delta::AddAllocation(allocation.clone())],
        };
        self.snapshot
            .apply(&batch)
            .map_err(|error| TestkitError::Unsatisfiable(error.to_string()))
    }
}

impl GoldenScenario {
    /// Places the scenario's workload on its cluster with the default
    /// policy — the policy's placement settings and search budget, the
    /// default weights, no calibrated performance model — as a
    /// scheduling cycle does: a gang through [`Placer::place_gang`],
    /// an inference service through [`ReplicaPlacer::place_replicas`],
    /// every replica or none.
    ///
    /// # Errors
    ///
    /// [`TestkitError::Unsatisfiable`] if the scenario itself is
    /// broken: its state cannot be built, or the placer refuses the
    /// request as malformed.
    pub fn run(&self) -> Result<ScenarioOutcome> {
        let broken = |what: &dyn std::fmt::Display| {
            TestkitError::Unsatisfiable(format!("{}: {what}", self.name))
        };
        let policy = PolicyConfig::default();
        let (topology, facts) = (self.fixture)();
        let topology = Arc::new(topology);
        let snapshot = (self.snapshot)(
            SnapshotFixture::new(topology.clone()).config(policy.index.clone()),
            &topology,
            &facts,
        )
        .build()
        .map_err(|error| broken(&error))?;
        let workload = (self.workload)(&topology, &facts);
        let plan = plan_workload(&workload).map_err(|error| broken(&error))?;

        let (candidates, pending) = match &plan {
            WorkloadPlan::Gang(gang) => {
                let mut placer = Placer::new(
                    topology.clone(),
                    policy.placement,
                    Weights::default(),
                    policy.budget,
                    None,
                )
                .map_err(|error| broken(&error))?;
                match placer.place_gang(&snapshot, gang) {
                    PlacementOutcome::Placed(GangPlacement { mut candidates, .. }) => {
                        candidates.sort_by(|a, b| a.role().cmp(b.role()));
                        (candidates, None)
                    }
                    PlacementOutcome::Pending(trail) => (Vec::new(), Some(trail)),
                }
            }
            WorkloadPlan::Replicas { request, count, .. } => {
                let mut placer = ReplicaPlacer::new(
                    topology.clone(),
                    policy.placement,
                    Weights::default(),
                    policy.budget,
                    None,
                )
                .map_err(|error| broken(&error))?;
                let mut candidates = Vec::new();
                let mut pending = None;
                for outcome in placer.place_replicas(&snapshot, request, *count, &[]) {
                    match outcome {
                        PlacementOutcome::Placed(placement) => {
                            candidates.extend(placement.candidates);
                        }
                        PlacementOutcome::Pending(trail) => {
                            pending.get_or_insert(trail);
                        }
                    }
                }
                // Every replica or none, as a cycle has it.
                if pending.is_some() {
                    candidates.clear();
                }
                (candidates, pending)
            }
        };
        let allocation = match pending {
            Some(_) => None,
            None => Some(
                allocation_of(
                    &workload,
                    candidates,
                    matches!(plan, WorkloadPlan::Replicas { .. }),
                )
                .map_err(|error| broken(&error))?,
            ),
        };

        let mut text = format!(
            "# {}: {}\n# fixture {}; {} of {} GPU(s)\n",
            self.name,
            self.about,
            facts.name,
            describe(&workload),
            workload.total_gpus(),
        );
        match (&allocation, &pending) {
            (Some(allocation), _) => text.push_str(&render_placement(&topology, allocation)),
            (None, Some(trail)) => {
                text.push_str("pending:\n");
                text.push_str(&render_reasons(&topology, trail));
            }
            (None, None) => text.push_str("pending:\n(no reasons)\n"),
        }
        Ok(ScenarioOutcome {
            topology,
            snapshot,
            workload,
            allocation,
            pending,
            text,
        })
    }
}

/// A workload in a few words: its kind and its role sets.
fn describe(workload: &Workload) -> String {
    let kind = canonical_json(&workload.kind());
    let roles: Vec<String> = workload
        .role_sets()
        .iter()
        .map(|set| {
            let shape = set.shape().map_or(String::new(), |shape| {
                format!(" tp{} pp{} dp{}", shape.tp(), shape.pp(), shape.dp())
            });
            format!(
                "{} {}x{}{shape}",
                set.name(),
                set.replicas(),
                set.gpus_per_replica()
            )
        })
        .collect();
    format!("{} [{}]", kind.trim_matches('"'), roles.join(", "))
}

/// The Committed allocation `{workload}-golden` of `candidates`: the
/// candidates of a gang, one for each role set, whose ranks are the
/// gang's; or those of a service's replicas, one each in replica
/// order, whose ranks run on from replica to replica.
fn allocation_of(
    workload: &Workload,
    candidates: Vec<Candidate>,
    replicas: bool,
) -> Result<Allocation> {
    let mut ranks = Vec::new();
    let mut partitions: BTreeMap<DomainId, Vec<GpuId>> = BTreeMap::new();
    let mut bandwidth: BTreeMap<LinkId, u64> = BTreeMap::new();
    let mut spares = Vec::new();
    for candidate in candidates {
        let mut slots = candidate.ranks().to_vec();
        slots.sort_by_key(|slot| slot.rank);
        for slot in slots {
            let rank = if replicas {
                ranks.len() as u32
            } else {
                slot.rank
            };
            ranks.push(RankAssignment {
                rank,
                role: slot.role,
                gpu: slot.gpu,
                nic: slot.nic,
            });
        }
        for claim in candidate.partitions() {
            partitions
                .entry(claim.nvlink_domain())
                .or_default()
                .extend_from_slice(claim.gpus());
        }
        for reserved in candidate.bandwidth() {
            let total = bandwidth.entry(reserved.link()).or_insert(0);
            *total = total.saturating_add(reserved.mbps());
        }
        spares.extend_from_slice(candidate.spares());
    }
    let partitions = partitions
        .into_iter()
        .map(|(domain, gpus)| PartitionClaim::new(domain, gpus))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    let bandwidth = bandwidth
        .into_iter()
        .map(|(link, mbps)| BandwidthReservation::new(link, mbps))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    Ok(Allocation::new(
        AllocationId::new(format!("{}-golden", workload.id()))?,
        workload.id().clone(),
        Attempt::new(1),
        Epoch::new(1),
        ranks,
        partitions,
        None,
        bandwidth,
        spares,
        AllocationState::Committed,
    )?)
}

/// What a scenario's workload asks of where it runs, beyond its GPUs.
#[derive(Clone, Debug, Default)]
struct Asks {
    require: Vec<DomainSelector>,
    forbid: Vec<DomainSelector>,
    plane: Option<PlaneId>,
    isolation: IsolationLevel,
    spares: Option<(u32, u32)>,
}

/// A role set of a training gang: `tp × pp × dp` GPUs in workers of
/// `tp`, with the traffic the generators give that shape.
fn gang(name: &str, tp: u32, pp: u32, dp: u32) -> RoleSet {
    let shape = ParallelismShape::new(tp, pp, dp, 1, 1).expect("a scenario's shape is valid");
    let comm = comm_profile_for(&shape);
    RoleSet::new(name, pp * dp, tp, Some(shape), Some(comm))
        .expect("a scenario's role set is valid")
}

/// A scenario's workload `name` of `kind`, made of `role_sets`, on the
/// fixture's GPU model.
fn workload(
    name: &str,
    kind: WorkloadKind,
    role_sets: Vec<RoleSet>,
    facts: &FixtureFacts,
    asks: Asks,
) -> Workload {
    let constraints = Constraints::new(
        GpuSelector::Model(facts.model.clone()),
        GpuSlice::Whole,
        asks.require,
        asks.forbid,
        asks.plane,
        asks.isolation,
        None,
        None,
    );
    let made = (|| -> Result<Workload> {
        Ok(Workload::new(
            WorkloadId::new(name)?,
            "golden".parse()?,
            "golden".parse()?,
            "golden".parse()?,
            "normal".parse()?,
            kind,
            role_sets,
            constraints,
            Preferences::default(),
            SparePolicy::new(asks.spares)?,
            LifecyclePolicy::new(true, DurationMs::from_millis(1_000), None, None, None)?,
            Timestamp::UNIX_EPOCH,
        )?)
    })();
    made.unwrap_or_else(|error| panic!("the workload of scenario {name}: {error}"))
}

/// A training gang of one role set.
fn training(name: &str, tp: u32, pp: u32, dp: u32, facts: &FixtureFacts, asks: Asks) -> Workload {
    workload(
        name,
        WorkloadKind::Training,
        vec![gang("worker", tp, pp, dp)],
        facts,
        asks,
    )
}

/// The domain of `topology` called `name`.
fn domain_named(topology: &Topology, name: &str) -> DomainId {
    topology
        .domains()
        .find(|domain| domain.name() == name)
        .map(|domain| domain.id())
        .unwrap_or_else(|| panic!("the fixture has no domain {name}"))
}

/// A health record of `component`, in `state` since time zero.
fn unwell(component: ComponentRef, state: HealthState, risk: u16, why: &str) -> HealthRecord {
    HealthRecord::new(
        component,
        state,
        RiskScore::new(risk).expect("a risk of at most 1 000"),
        vec![why.to_owned()],
        Timestamp::UNIX_EPOCH,
    )
}

/// The cluster as it is: empty and healthy.
fn untouched(fixture: SnapshotFixture, _: &Topology, _: &FixtureFacts) -> SnapshotFixture {
    fixture
}

/// The catalogue: placements on the [fixtures] whose
/// results are worth pinning, each small enough to check by hand.
///
/// | Scenario | Fixture | What it shows |
/// | --- | --- | --- |
/// | `compact-training-empty` | one NVL72 rack | A gang on an empty cluster is packed. |
/// | `split-across-oversubscribed` | two zones at 2:1 | A gang with three GPUs free in each zone crosses the oversubscribed boundary, and reserves bandwidth on the uplinks. |
/// | `split-refused-over-bandwidth` | two zones at 2:1 | A gang too large for a zone asks more of the uplinks than they admit: pending. |
/// | `rail-aligned-pairs` | two hosts, two rails | Data-parallel peers on different hosts share a rail. |
/// | `spares-beside-ranks` | one NVL72 rack | Hot spares are held beside the ranks. |
/// | `forbidden-domain` | two zones at 2:1 | A gang stays out of a zone it must not use. |
/// | `plane-pinned` | two planes | Every rank sends on the plane asked for. |
/// | `degraded-link-avoided` | a degraded uplink | A gang that fits beside the degraded uplink does not cross it. |
/// | `degraded-link-refused` | a degraded uplink | A gang that would have to cross the degraded uplink waits. |
/// | `inference-spread` | two zones at 2:1 | The replicas of a service are spread. |
/// | `fragmented-cluster` | two zones at 2:1 | Groups of three on a cluster with one GPU taken out of three hosts: the hosts with three left are used, the whole one is kept whole. |
/// | `exclusive-node` | two planes | A workload that wants its hosts to itself takes the empty one. |
/// | `multi-role-gang` | two zones at 2:1 | A gang of two role sets, ranks role by role. |
/// | `pending-no-nvlink-domain` | two hosts, two rails | A group larger than any NVLink domain: pending, with reasons. |
/// | `pending-reservation-held` | two planes | GPUs held for another workload: pending, with reasons. |
/// | `unhealthy-gpus-passed-over` | two planes | A gang avoids a degraded GPU and a quarantined one. |
#[must_use]
pub fn golden_scenarios() -> Vec<GoldenScenario> {
    vec![
        GoldenScenario {
            name: "compact-training-empty",
            about: "a gang on an empty cluster is packed",
            fixture: fixtures::one_nvl72_rack,
            snapshot: untouched,
            workload: |_, facts| training("compact", 4, 1, 2, facts, Asks::default()),
        },
        GoldenScenario {
            name: "split-across-oversubscribed",
            about: "a gang with three GPUs free in each zone crosses the oversubscribed boundary",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: |fixture, _, facts| {
                let held = |names: [&str; 5]| names.map(|name| facts.gpu(name));
                fixture
                    .occupy(
                        &held(["n0g0", "n0g1", "n0g2", "n0g3", "n1g0"]),
                        "resident-a",
                    )
                    .occupy(
                        &held(["n2g0", "n2g1", "n2g2", "n2g3", "n3g0"]),
                        "resident-b",
                    )
            },
            workload: |_, facts| training("split", 3, 1, 2, facts, Asks::default()),
        },
        GoldenScenario {
            name: "split-refused-over-bandwidth",
            about: "a gang too large for a zone asks more of the uplinks than they admit",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: untouched,
            workload: |_, facts| training("heavy", 4, 1, 3, facts, Asks::default()),
        },
        GoldenScenario {
            name: "rail-aligned-pairs",
            about: "data-parallel peers on different hosts share a rail",
            fixture: fixtures::two_node_two_rail,
            snapshot: untouched,
            workload: |_, facts| training("rails", 2, 1, 2, facts, Asks::default()),
        },
        GoldenScenario {
            name: "spares-beside-ranks",
            about: "hot spares are held beside the ranks",
            fixture: fixtures::one_nvl72_rack,
            snapshot: untouched,
            workload: |_, facts| {
                let asks = Asks {
                    spares: Some((1, 8)),
                    ..Asks::default()
                };
                training("spared", 4, 1, 4, facts, asks)
            },
        },
        GoldenScenario {
            name: "forbidden-domain",
            about: "a gang stays out of a zone it must not use",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: untouched,
            workload: |topology, facts| {
                let asks = Asks {
                    forbid: vec![DomainSelector::ById(domain_named(topology, "z0"))],
                    ..Asks::default()
                };
                training("fenced", 4, 1, 2, facts, asks)
            },
        },
        GoldenScenario {
            name: "plane-pinned",
            about: "every rank sends on the plane asked for",
            fixture: fixtures::dual_plane_small,
            snapshot: untouched,
            workload: |_, facts| {
                let asks = Asks {
                    plane: Some(PlaneId::new(1)),
                    ..Asks::default()
                };
                training("pinned", 4, 1, 2, facts, asks)
            },
        },
        GoldenScenario {
            name: "degraded-link-avoided",
            about: "a gang that fits beside the degraded uplink does not cross it",
            fixture: fixtures::degraded_link,
            snapshot: |fixture, _, facts| {
                fixture
                    .health(unwell(
                        ComponentRef::Link(facts.link("degraded")),
                        HealthState::Degraded,
                        600,
                        "bit errors",
                    ))
                    .occupy(&[facts.gpu("n0g1")], "resident")
            },
            workload: |_, facts| training("beside", 1, 1, 2, facts, Asks::default()),
        },
        GoldenScenario {
            name: "degraded-link-refused",
            about: "a gang that would have to cross the degraded uplink waits",
            fixture: fixtures::degraded_link,
            snapshot: |fixture, _, facts| {
                fixture
                    .health(unwell(
                        ComponentRef::Link(facts.link("degraded")),
                        HealthState::Degraded,
                        600,
                        "bit errors",
                    ))
                    .occupy(&[facts.gpu("n0g1")], "resident")
            },
            workload: |_, facts| training("across", 1, 1, 3, facts, Asks::default()),
        },
        GoldenScenario {
            name: "inference-spread",
            about: "the replicas of a service are spread",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: untouched,
            workload: |_, facts| {
                let shape = ParallelismShape::new(2, 1, 1, 1, 1).expect("a valid shape");
                let servers =
                    RoleSet::new("server", 3, 2, Some(shape), None).expect("a valid role set");
                workload(
                    "service",
                    WorkloadKind::Inference,
                    vec![servers],
                    facts,
                    Asks::default(),
                )
            },
        },
        GoldenScenario {
            name: "fragmented-cluster",
            about: "groups of three on a cluster with one GPU taken out of three hosts",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: |fixture, _, facts| {
                fixture
                    .occupy(&[facts.gpu("n0g0")], "stray-a")
                    .occupy(&[facts.gpu("n1g1")], "stray-b")
                    .occupy(&[facts.gpu("n2g2")], "stray-c")
            },
            workload: |_, facts| training("pieces", 3, 1, 2, facts, Asks::default()),
        },
        GoldenScenario {
            name: "exclusive-node",
            about: "a workload that wants its hosts to itself takes the empty one",
            fixture: fixtures::dual_plane_small,
            snapshot: |fixture, _, facts| fixture.occupy(&[facts.gpu("n0g0")], "resident"),
            workload: |_, facts| {
                let asks = Asks {
                    isolation: IsolationLevel::ExclusiveNode,
                    ..Asks::default()
                };
                training("alone", 2, 1, 1, facts, asks)
            },
        },
        GoldenScenario {
            name: "multi-role-gang",
            about: "a gang of two role sets, ranks role by role",
            fixture: fixtures::oversubscribed_two_zone,
            snapshot: untouched,
            workload: |_, facts| {
                let coordinator =
                    RoleSet::new("coordinator", 1, 2, None, None).expect("a valid role set");
                workload(
                    "roles",
                    WorkloadKind::Training,
                    vec![coordinator, gang("worker", 4, 1, 2)],
                    facts,
                    Asks::default(),
                )
            },
        },
        GoldenScenario {
            name: "pending-no-nvlink-domain",
            about: "a group larger than any NVLink domain: pending, with reasons",
            fixture: fixtures::two_node_two_rail,
            snapshot: untouched,
            workload: |_, facts| training("wide", 4, 1, 1, facts, Asks::default()),
        },
        GoldenScenario {
            name: "pending-reservation-held",
            about: "GPUs held for another workload: pending, with reasons",
            fixture: fixtures::dual_plane_small,
            snapshot: |fixture, topology, _| fixture.reserve("r-held", "other", topology.root(), 6),
            workload: |_, facts| training("late", 4, 1, 1, facts, Asks::default()),
        },
        GoldenScenario {
            name: "unhealthy-gpus-passed-over",
            about: "a gang avoids a degraded GPU and a quarantined one",
            fixture: fixtures::dual_plane_small,
            snapshot: |fixture, _, facts| {
                fixture
                    .health(unwell(
                        ComponentRef::Gpu(facts.gpu("n0g0")),
                        HealthState::Degraded,
                        700,
                        "ecc errors",
                    ))
                    .health(unwell(
                        ComponentRef::Gpu(facts.gpu("n0g1")),
                        HealthState::Quarantined,
                        1_000,
                        "fell off the bus",
                    ))
            },
            workload: |_, facts| training("careful", 2, 1, 2, facts, Asks::default()),
        },
    ]
}

/// What every scenario of the catalogue produces, by name, in the
/// catalogue's order: what its golden file holds.
///
/// # Errors
///
/// What [`GoldenScenario::run`] returns, of the first scenario that is
/// broken.
pub fn placement_outputs() -> Result<Vec<(&'static str, String)>> {
    golden_scenarios()
        .iter()
        .map(|scenario| Ok((scenario.name, scenario.run()?.text)))
        .collect()
}

/// Runs every scenario of the catalogue with the default policy and
/// compares what it produces — the map of the placement, or the
/// reasons it waits — with `{dir}/{name}.golden`; with [`UPDATE_ENV`]
/// set, writes the files instead.
///
/// # Errors
///
/// [`TestkitError::Golden`] naming every scenario whose file is
/// missing or differs, each with its diff;
/// [`TestkitError::Unsatisfiable`] if a scenario is broken.
pub fn check_placement_goldens(dir: &Path) -> Result<usize> {
    let mut wrong = Vec::new();
    let outputs = placement_outputs()?;
    for (name, text) in &outputs {
        if let Err(error) = Golden::new(dir, name).check_text(text) {
            wrong.push(format!("{name}: {error}"));
        }
    }
    if wrong.is_empty() {
        Ok(outputs.len())
    } else {
        Err(TestkitError::Golden(format!(
            "{} of {} placement goldens differ:\n\n{}",
            wrong.len(),
            outputs.len(),
            wrong.join("\n\n")
        )))
    }
}

/// [`check_placement_goldens`], as an assertion: every scenario is run
/// and compared, and the failure lists all that differ.
///
/// # Panics
///
/// If a golden file is missing or differs, or a scenario is broken.
#[track_caller]
pub fn run_placement_goldens(dir: &Path) {
    if let Err(error) = check_placement_goldens(dir) {
        panic!("{error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diff_marks_the_fewest_lines() {
        assert_eq!(line_diff("a\nb\nc\n", "a\nb\nc\n"), "");
        assert_eq!(line_diff("", ""), "");
        // One line changed in the middle of seven.
        let old = "1\n2\n3\n4\n5\n6\n7\n";
        let new = "1\n2\n3\nfour\n5\n6\n7\n";
        assert_eq!(
            line_diff(old, new),
            "@@ -2 +2 @@\n  2\n  3\n- 4\n+ four\n  5\n  6\n"
        );
        // Lines added at the end, and at the start.
        assert_eq!(
            line_diff("a\n", "a\nb\nc\n"),
            "@@ -1 +1 @@\n  a\n+ b\n+ c\n"
        );
        assert_eq!(
            line_diff("c\n", "a\nb\nc\n"),
            "@@ -1 +1 @@\n+ a\n+ b\n  c\n"
        );
        // Everything gone.
        assert_eq!(line_diff("a\nb\n", ""), "@@ -1 +1 @@\n- a\n- b\n");
        // A line moved is one line gone and one come, not everything
        // between.
        let diff = line_diff("x\na\nb\nc\nd\n", "a\nb\nc\nd\nx\n");
        assert_eq!(
            diff.matches("\n- ").count() + diff.matches("\n+ ").count(),
            2,
            "{diff}"
        );
    }

    #[test]
    fn two_changes_far_apart_are_two_parts() {
        let old: String = (1..=30).map(|n| format!("line {n}\n")).collect();
        let new = old
            .replace("line 3\n", "line three\n")
            .replace("line 27\n", "");
        let diff = line_diff(&old, &new);
        assert_eq!(diff.matches("@@").count(), 4, "{diff}");
        assert!(diff.contains("@@ -1 +1 @@\n  line 1\n  line 2\n- line 3\n+ line three\n"));
        assert!(diff.contains("@@ -25 +25 @@\n  line 25\n  line 26\n- line 27\n  line 28\n"));
    }

    /// The edits of a diff, applied, give the new text; the kept lines
    /// are a longest common subsequence.
    #[test]
    fn the_edits_turn_the_one_into_the_other() {
        let mut rng = crate::Rng::new(crate::Seed::new(11));
        for _ in 0..300 {
            let draw = |rng: &mut crate::Rng| -> Vec<String> {
                (0..rng.below(12))
                    .map(|_| rng.below(4).to_string())
                    .collect()
            };
            let (old, new) = (draw(&mut rng), draw(&mut rng));
            let (a, b): (Vec<&str>, Vec<&str>) = (
                old.iter().map(String::as_str).collect(),
                new.iter().map(String::as_str).collect(),
            );
            let edits = edits(&a, &b);
            let kept_old: Vec<&str> = edits
                .iter()
                .filter(|(edit, _)| *edit != Edit::Add)
                .map(|(_, line)| *line)
                .collect();
            let kept_new: Vec<&str> = edits
                .iter()
                .filter(|(edit, _)| *edit != Edit::Remove)
                .map(|(_, line)| *line)
                .collect();
            assert_eq!((kept_old, kept_new), (a.clone(), b.clone()));
            // The longest common subsequence, the slow way.
            let mut table = vec![vec![0_usize; b.len() + 1]; a.len() + 1];
            for i in 0..a.len() {
                for j in 0..b.len() {
                    table[i + 1][j + 1] = if a[i] == b[j] {
                        table[i][j] + 1
                    } else {
                        table[i][j + 1].max(table[i + 1][j])
                    };
                }
            }
            let kept = edits.iter().filter(|(edit, _)| *edit == Edit::Keep).count();
            assert_eq!(kept, table[a.len()][b.len()], "{old:?} {new:?}");
        }
    }

    #[test]
    fn pretty_json_is_canonical_and_reads_back() {
        #[derive(Serialize)]
        struct Sample {
            zeta: Vec<u32>,
            alpha: BTreeMap<&'static str, Option<&'static str>>,
            empty: Vec<u32>,
            text: &'static str,
        }
        let sample = Sample {
            zeta: vec![1, 2],
            alpha: BTreeMap::from([("b", None), ("a", Some("x"))]),
            empty: Vec::new(),
            text: "a \"quoted\" {brace}, [bracket]: colon\\",
        };
        let pretty = pretty_json(&sample);
        assert_eq!(
            pretty,
            "{\n  \"alpha\": {\n    \"a\": \"x\",\n    \"b\": null\n  },\n  \"empty\": [],\n  \
             \"text\": \"a \\\"quoted\\\" {brace}, [bracket]: colon\\\\\",\n  \"zeta\": [\n    \
             1,\n    2\n  ]\n}\n"
        );
        let read: serde_json::Value = serde_json::from_str(&pretty).unwrap();
        assert_eq!(canonical_json(&read), canonical_json(&sample));
    }

    #[test]
    fn text_is_compared_by_its_lines() {
        assert_eq!(normalise("a\r\nb"), "a\nb\n");
        assert_eq!(normalise("a\nb\n\n\n"), "a\nb\n");
        assert_eq!(normalise(""), "\n");
        assert!(update_asked("1") && update_asked(" true ") && !update_asked("0"));
        assert!(!update_asked(""));
    }

    #[test]
    fn runs_of_ranks_are_written_short() {
        assert_eq!(runs(&[0, 1, 2, 3]), "0-3");
        assert_eq!(runs(&[0, 2, 3, 7]), "0,2-3,7");
        assert_eq!(runs(&[]), "");
    }

    #[test]
    fn a_map_has_a_line_for_each_nvlink_domain() {
        let (topology, facts) = fixtures::oversubscribed_two_zone();
        let gpus: Vec<GpuId> = ["n0g0", "n0g1", "n0g2", "n0g3", "n2g1", "n2g0"]
            .iter()
            .map(|name| facts.gpu(name))
            .collect();
        let allocation = Allocation::new(
            AllocationId::new("job-a1").unwrap(),
            WorkloadId::new("job").unwrap(),
            Attempt::new(1),
            Epoch::new(1),
            (0_u32..)
                .zip(&gpus)
                .map(|(rank, gpu)| {
                    // The NIC on the rail of the GPU's place in its host.
                    let host = topology.node(topology.gpu(*gpu).unwrap().node).unwrap();
                    let place = host.gpus().iter().position(|held| held == gpu).unwrap();
                    RankAssignment {
                        rank,
                        role: "worker".to_owned(),
                        gpu: *gpu,
                        nic: Some(host.nics()[place]),
                    }
                })
                .collect(),
            Vec::new(),
            None,
            Vec::new(),
            vec![facts.gpu("n2g3")],
            AllocationState::Committed,
        )
        .unwrap();
        assert_eq!(
            render_placement(&topology, &allocation),
            "z0/nvl0  n0[0 1 2 3]\n\
             z1/nvl2  n2[5 4 . s]\n\
             ranks 6, spares 1 | hops max 3, 0 pair(s) not joined | leaf domains 2, \
             oversubscribed crossings 2 | rails aligned 4/6 | planes 0\n"
        );
    }

    #[test]
    fn the_catalogue_has_distinct_names_fit_for_files() {
        let scenarios = golden_scenarios();
        assert!(scenarios.len() >= 12, "{}", scenarios.len());
        let names: BTreeSet<&str> = scenarios.iter().map(|scenario| scenario.name).collect();
        assert_eq!(names.len(), scenarios.len());
        for name in names {
            assert!(
                name.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
                "{name}"
            );
        }
    }
}
