//! The catalog of scenarios: every scenario a suite can name, with
//! what it is for and what it costs to run.
//!
//! [`Catalog::builtin`] holds the scenarios bundled with the workspace,
//! in its `scenarios/` directory, embedded in the crate; the table of
//! [`BUNDLED`] gives each its [tags](Tag) and its [cost](Cost).
//! [`Catalog::from_dir`] reads a directory of scenario files of one's
//! own, whose tags are written in a comment at the top of each:
//!
//! ```yaml
//! # A day of a rack that keeps losing power.
//! # tags: faults, regression
//! name: rack-loss
//! ...
//! ```
//!
//! and [`Catalog::merge`] puts two catalogs together, refusing a name
//! that both have.
//!
//! A scenario is [loaded](Catalog::load) with [`Overrides`]: its seed,
//! its horizon, its cluster, its cycle interval, how often its faults
//! come and fields of its policy, set over what the file says, and the result
//! [validated](Scenario::validate) again.
//!
//! ```
//! use topsched_sim::catalog::{Catalog, Overrides, Tag};
//! use topsched_sim::prelude::*;
//!
//! let catalog = Catalog::builtin();
//! let smoke: Vec<&str> = catalog
//!     .list(Some(Tag::Smoke))
//!     .iter()
//!     .map(|entry| entry.name.as_str())
//!     .collect();
//! assert!(smoke.contains(&"hgx-training-only"));
//!
//! let overrides = Overrides {
//!     seed: Some(Seed::new(7)),
//!     horizon_ms: Some(3_600_000),
//!     fault_multiplier_bp: Some(30_000), // three times the faults
//!     ..Overrides::default()
//! };
//! let scenario = catalog.load("hgx-training-only", &overrides)?;
//! assert_eq!((scenario.seed, scenario.horizon_ms), (Seed::new(7), 3_600_000));
//! # Ok::<(), SimError>(())
//! ```
//!
//! # Publishing
//!
//! The bundled scenarios are embedded with `include_str!`, by paths
//! relative to this file that assume the workspace's layout: the
//! scenarios are in `scenarios/` at the root of the workspace, two
//! directories above this crate. Packaged on its own, the crate would
//! not find them; it is not meant to be published to crates.io as it
//! is.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use topsched_simulator::compare::Variant;
use topsched_simulator::scenario::{ClusterSource, FaultSource, Scenario};
use topsched_simulator::{Result, SimError};
use topsched_testkit::Seed;

/// All of something, in basis points.
const FULL_BP: u64 = 10_000;

/// What a scenario is for. A scenario has as many as apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tag {
    /// Quick enough to run on every change: the smoke suite runs each
    /// for an hour.
    Smoke,
    /// Held to a baseline: the regression suite runs each with ten
    /// seeds.
    Regression,
    /// Of a cluster or a load at the size of production.
    Scale,
    /// Made to trip a scheduler up.
    Adversarial,
    /// With faults.
    Faults,
    /// With inference services.
    Inference,
    /// With training gangs.
    Training,
}

impl Tag {
    /// Every tag, in order.
    pub const ALL: [Self; 7] = [
        Self::Smoke,
        Self::Regression,
        Self::Scale,
        Self::Adversarial,
        Self::Faults,
        Self::Inference,
        Self::Training,
    ];

    /// The tag's name, as a file's `# tags:` line writes it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Regression => "regression",
            Self::Scale => "scale",
            Self::Adversarial => "adversarial",
            Self::Faults => "faults",
            Self::Inference => "inference",
            Self::Training => "training",
        }
    }
}

impl fmt::Display for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Tag {
    type Err = SimError;

    /// A tag by its name, in any case: `smoke`, `Faults`.
    fn from_str(text: &str) -> Result<Self> {
        let wanted = text.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|tag| tag.as_str() == wanted)
            .ok_or_else(|| {
                let known: Vec<&str> = Self::ALL.iter().map(|tag| tag.as_str()).collect();
                SimError::scenario(
                    "tags",
                    format!(
                        "{:?} is no tag; the tags are {}",
                        text.trim(),
                        known.join(", ")
                    ),
                )
            })
    }
}

/// About how long a scenario takes to run as it is written, in an
/// optimised build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cost {
    /// Seconds.
    Small,
    /// A minute or a few.
    Medium,
    /// Many minutes.
    Large,
}

impl Cost {
    /// The cost's name, as a file's `# cost:` line writes it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    /// A guess at the cost of a scenario of `gpus` GPUs run for
    /// `horizon_ms`: under 2 000 GPU-hours small, under 100 000
    /// medium, large above.
    #[must_use]
    pub fn of_size(gpus: u64, horizon_ms: u64) -> Self {
        let gpu_hours = u128::from(gpus) * u128::from(horizon_ms) / 3_600_000;
        match gpu_hours {
            0..2_000 => Self::Small,
            2_000..100_000 => Self::Medium,
            _ => Self::Large,
        }
    }
}

impl fmt::Display for Cost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Cost {
    type Err = SimError;

    fn from_str(text: &str) -> Result<Self> {
        let wanted = text.trim().to_ascii_lowercase();
        [Self::Small, Self::Medium, Self::Large]
            .into_iter()
            .find(|cost| cost.as_str() == wanted)
            .ok_or_else(|| {
                SimError::scenario(
                    "cost",
                    format!(
                        "{:?} is no cost; the costs are small, medium and large",
                        text.trim()
                    ),
                )
            })
    }
}

/// Where a scenario of the catalog is read from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum EntrySource {
    /// Embedded in the crate: the text of a bundled scenario file.
    Builtin(&'static str),
    /// A file, read when the scenario is loaded: its own file paths are
    /// taken relative to its directory.
    File(PathBuf),
}

/// A scenario of the catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    /// The scenario's name: the `name` its file gives it.
    pub name: String,
    /// What it is for.
    pub tags: BTreeSet<Tag>,
    /// What it is: its file's `description`.
    pub description: String,
    /// About how long it takes to run.
    pub estimated_cost: Cost,
    /// Where it is read from.
    pub source: EntrySource,
}

impl CatalogEntry {
    /// Whether the entry has `tag`.
    #[must_use]
    pub fn has(&self, tag: Tag) -> bool {
        self.tags.contains(&tag)
    }
}

/// A scenario bundled with the workspace: the file it is in, its text,
/// its tags and its cost.
#[derive(Clone, Copy, Debug)]
pub struct Bundled {
    /// The file's name in `scenarios/`.
    pub file: &'static str,
    /// The file's text.
    pub text: &'static str,
    /// What the scenario is for.
    pub tags: &'static [Tag],
    /// About how long it takes to run as it is written.
    pub cost: Cost,
}

/// Embeds the bundled scenario `$file` of the workspace's `scenarios/`
/// directory.
macro_rules! bundled {
    ($file:literal, [$($tag:ident),* $(,)?], $cost:ident) => {
        Bundled {
            file: $file,
            text: include_str!(concat!("../../../scenarios/", $file)),
            tags: &[$(Tag::$tag),*],
            cost: Cost::$cost,
        }
    };
}

/// Every scenario of the workspace's `scenarios/` directory, with its
/// tags and its cost. A test reads the directory and holds it against
/// this table: a scenario added there is added here.
///
/// | Scenario | Tags | Cost | Why |
/// | --- | --- | --- | --- |
/// | `failure-heavy` | faults, training, inference | large | Ten times the published fault rate on 1 152 GPUs for a day, with gangs that hold hot spares. Its backlog makes it costly, and what it measures is the fault path, which the integration tests hold it to; it is held to no baseline. |
/// | `fragmentation-trap` | smoke, regression, adversarial, training | small | One trap set at the start; quick, and a placement policy that scatters shows at once. |
/// | `hgx-busy` | regression, training | small | A training load one scalable unit can just carry, with large gangs waiting for whole nodes among small jobs: the regression suite's measure of packing, reservations and backfill. |
/// | `hgx-training-only` | smoke, training, faults | medium | The steady day of one scalable unit. Not a regression scenario: its backlog makes six hours of it take two and a half minutes unoptimised, with 300 000 entries of log, ten times over. |
/// | `large-20k` | scale, training, faults | large | Ten thousand jobs on 20 480 GPUs: the scale suite, alone. |
/// | `nvl72-mixed` | smoke, training, inference, faults | medium | The one mixed load of training and services: what inference availability is measured on. Not a regression scenario, for its cost: six hours of it take six and a half minutes unoptimised. |
/// | `nvl72-steady` | regression, training, inference, faults | small | `nvl72-mixed` at a quarter of its rate, which the cluster can carry: the scheduler has room to choose, and the regression suite measures by it what it chooses by — the hops of its placements, and the availability of its services. |
/// | `quota-storm` | smoke, regression, adversarial, training | small | Admission under three times the cluster's worth of demand at once. |
/// | `starvation-trap` | regression, adversarial, training | medium | A large gang beside three hours and twenty minutes of small jobs of a higher class, which must do it no harm. It lasts past the first hour, so it is no smoke test. |
pub const BUNDLED: [Bundled; 9] = [
    bundled!("failure-heavy.yaml", [Faults, Training, Inference], Large),
    bundled!(
        "fragmentation-trap.yaml",
        [Smoke, Regression, Adversarial, Training],
        Small
    ),
    bundled!("hgx-busy.yaml", [Regression, Training], Small),
    bundled!("hgx-training-only.yaml", [Smoke, Training, Faults], Medium),
    bundled!("large-20k.yaml", [Scale, Training, Faults], Large),
    bundled!(
        "nvl72-mixed.yaml",
        [Smoke, Training, Inference, Faults],
        Medium
    ),
    bundled!(
        "nvl72-steady.yaml",
        [Regression, Training, Inference, Faults],
        Small
    ),
    bundled!(
        "quota-storm.yaml",
        [Smoke, Regression, Adversarial, Training],
        Small
    ),
    bundled!(
        "starvation-trap.yaml",
        [Regression, Adversarial, Training],
        Medium
    ),
];

/// What a [`load`](Catalog::load) sets over a scenario. Each field left
/// `None` leaves the scenario as its file says.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Overrides {
    /// The seed everything random follows from.
    pub seed: Option<Seed>,
    /// How long the run lasts, in milliseconds.
    pub horizon_ms: Option<u64>,
    /// The cluster. The standard tenancy's quotas follow it; a tenancy
    /// written out does not.
    pub cluster: Option<ClusterSource>,
    /// The longest time between two cycles, in milliseconds. A minimum
    /// gap above it is lowered to it.
    pub cycle_interval_ms: Option<u64>,
    /// How often faults come, in basis points of the scenario's fault
    /// model's rate: 10 000 leaves it, 20 000 doubles it, 0 has none.
    /// The rate is rounded down. Only a scenario whose faults are drawn
    /// from a model has a rate to scale: for any other, anything but
    /// 10 000 is refused.
    pub fault_multiplier_bp: Option<u32>,
    /// Fields of the policy, set over the scenario's policy and over
    /// its own overrides, field by field, as the scenario's
    /// [`policy_overrides`](Scenario::policy_overrides) are: `{
    /// reservations_enabled: false }`, `{ weight_scale_bp: { hops: 0 }
    /// }`. It is how a suite runs its scenarios under another policy
    /// than they are written with.
    pub policy_overrides: Option<serde_json::Map<String, serde_json::Value>>,
}

impl Overrides {
    /// Whether nothing is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// The overrides, with `seed` in place of theirs.
    #[must_use]
    pub fn with_seed(&self, seed: Seed) -> Self {
        Self {
            seed: Some(seed),
            ..self.clone()
        }
    }

    /// Sets the overrides over `scenario`, and validates the result.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `overrides.fault_multiplier_bp` for a
    /// multiplier on faults that are not drawn from a model, and with
    /// the path of the field at fault if the scenario no longer
    /// [validates](Scenario::validate).
    pub fn apply(&self, scenario: &mut Scenario) -> Result<()> {
        if let Some(seed) = self.seed {
            scenario.seed = seed;
        }
        if let Some(horizon) = self.horizon_ms {
            scenario.horizon_ms = horizon;
        }
        if let Some(cluster) = &self.cluster {
            scenario.cluster = cluster.clone();
        }
        if let Some(interval) = self.cycle_interval_ms {
            scenario.engine.cycle_interval_ms = interval;
            scenario.engine.min_gap_ms = scenario.engine.min_gap_ms.min(interval);
        }
        if let Some(fields) = &self.policy_overrides {
            *scenario = Variant::Overrides(fields.clone()).of(scenario);
        }
        match (self.fault_multiplier_bp, &mut scenario.faults) {
            (None, _) => {}
            (Some(bp), FaultSource::Model(model)) => {
                let rate = u64::from(model.rate_per_million_gpu_hours) * u64::from(bp) / FULL_BP;
                model.rate_per_million_gpu_hours = u32::try_from(rate).map_err(|_| {
                    SimError::scenario(
                        "overrides.fault_multiplier_bp",
                        format!("{bp} basis points of the rate is more than a rate holds"),
                    )
                })?;
            }
            (Some(bp), _) if u64::from(bp) == FULL_BP => {}
            (Some(bp), _) => {
                return Err(SimError::scenario(
                    "overrides.fault_multiplier_bp",
                    format!(
                        "{bp} basis points of a rate, and scenario {:?} draws no faults from a \
                         model: it has no rate to scale",
                        scenario.name
                    ),
                ));
            }
        }
        scenario.validate()
    }
}

/// The scenarios a suite can name, by name. See the
/// [module documentation](self).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Catalog {
    entries: BTreeMap<String, CatalogEntry>,
}

/// The tags and the cost written in the comment at the top of a
/// scenario file: lines `# tags: smoke, faults` and `# cost: small`,
/// among the comment lines before the first line that is not one.
fn header(text: &str) -> Result<(BTreeSet<Tag>, Option<Cost>)> {
    let mut tags = BTreeSet::new();
    let mut cost = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(comment) = line.strip_prefix('#') else {
            break;
        };
        let comment = comment.trim();
        if let Some(list) = comment.strip_prefix("tags:") {
            for tag in list.split(',').filter(|tag| !tag.trim().is_empty()) {
                tags.insert(tag.parse()?);
            }
        } else if let Some(written) = comment.strip_prefix("cost:") {
            cost = Some(written.parse()?);
        }
    }
    Ok((tags, cost))
}

impl Catalog {
    /// An empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The scenarios bundled with the workspace: every one of
    /// [`BUNDLED`], with its tags and its cost.
    ///
    /// # Panics
    ///
    /// If a bundled scenario is not a valid scenario, or two have one
    /// name; the crate's tests read every one.
    #[must_use]
    pub fn builtin() -> Self {
        let mut catalog = Self::new();
        for bundled in &BUNDLED {
            let scenario = Scenario::from_yaml_str(bundled.text)
                .unwrap_or_else(|error| panic!("bundled scenario {}: {error}", bundled.file));
            let entry = CatalogEntry {
                name: scenario.name.clone(),
                tags: bundled.tags.iter().copied().collect(),
                description: scenario.description,
                estimated_cost: bundled.cost,
                source: EntrySource::Builtin(bundled.text),
            };
            let name = entry.name.clone();
            let before = catalog.entries.insert(name.clone(), entry);
            assert!(before.is_none(), "two bundled scenarios are named {name}");
        }
        catalog
    }

    /// The scenarios of the YAML files — `.yaml` and `.yml` — in the
    /// directory `dir`, each by the name it gives itself, with the tags
    /// and the cost its comment at the top says. A file that says no
    /// cost is given the [cost of its size](Cost::of_size) if its
    /// cluster is a preset, and a medium cost otherwise.
    ///
    /// # Errors
    ///
    /// [`SimError::Io`] if the directory cannot be read;
    /// [`SimError::Scenario`] as [`Scenario::load`], with the file's
    /// name in front of the message, if a file is not a valid scenario
    /// or names a tag or cost that is none; and if two files give the
    /// same name.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let listing = std::fs::read_dir(dir)
            .map_err(|error| SimError::Io(format!("{}: {error}", dir.display())))?;
        let mut files: Vec<PathBuf> = listing
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.is_file()
                    && path
                        .extension()
                        .is_some_and(|ext| ext == "yaml" || ext == "yml")
            })
            .collect();
        files.sort();
        let mut catalog = Self::new();
        for file in files {
            let in_file = |error: SimError| match error {
                SimError::Scenario { path, message } => SimError::Scenario {
                    path,
                    message: format!("{}: {message}", file.display()),
                },
                other => other,
            };
            let text = std::fs::read_to_string(&file)
                .map_err(|error| SimError::Io(format!("{}: {error}", file.display())))?;
            let (tags, cost) = header(&text).map_err(in_file)?;
            let scenario = Scenario::load(&file).map_err(in_file)?;
            let estimated_cost = cost.unwrap_or(match &scenario.cluster {
                ClusterSource::Preset(preset) => {
                    Cost::of_size(u64::from(preset.gpu_count()), scenario.horizon_ms)
                }
                _ => Cost::Medium,
            });
            let entry = CatalogEntry {
                name: scenario.name.clone(),
                tags,
                description: scenario.description,
                estimated_cost,
                source: EntrySource::File(file.clone()),
            };
            if let Some(before) = catalog.entries.get(&entry.name) {
                return Err(SimError::scenario(
                    "name",
                    format!(
                        "{} and {} both name a scenario {:?}",
                        source_shown(&before.source),
                        file.display(),
                        entry.name
                    ),
                ));
            }
            catalog.entries.insert(entry.name.clone(), entry);
        }
        Ok(catalog)
    }

    /// This catalog and `other` together.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] at `name`, listing every name both have:
    /// a suite that names one of them could not say which it means.
    pub fn merge(mut self, other: Self) -> Result<Self> {
        let both: Vec<&str> = other
            .entries
            .keys()
            .filter(|name| self.entries.contains_key(*name))
            .map(String::as_str)
            .collect();
        if !both.is_empty() {
            return Err(SimError::scenario(
                "name",
                format!("both catalogs have a scenario named {}", both.join(", ")),
            ));
        }
        self.entries.extend(other.entries);
        Ok(self)
    }

    /// The scenario named `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CatalogEntry> {
        self.entries.get(name)
    }

    /// The scenarios with `tag`, or all of them, in the order of their
    /// names.
    #[must_use]
    pub fn list(&self, tag: Option<Tag>) -> Vec<&CatalogEntry> {
        self.entries
            .values()
            .filter(|entry| tag.is_none_or(|tag| entry.has(tag)))
            .collect()
    }

    /// How many scenarios there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether there is none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The scenario named `name`, read from its source, with
    /// `overrides` set over it and validated again.
    ///
    /// # Errors
    ///
    /// [`SimError::Scenario`] if there is no such scenario, and as
    /// [`Overrides::apply`]; [`SimError::Io`] or
    /// [`SimError::Scenario`] as [`Scenario::load`] if its file can no
    /// longer be read.
    pub fn load(&self, name: &str, overrides: &Overrides) -> Result<Scenario> {
        let entry = self.get(name).ok_or_else(|| {
            let known: Vec<&str> = self.entries.keys().map(String::as_str).collect();
            SimError::scenario(
                "scenario",
                format!(
                    "there is no scenario {name:?} in the catalog; it has {}",
                    known.join(", ")
                ),
            )
        })?;
        let mut scenario = match &entry.source {
            EntrySource::Builtin(text) => Scenario::from_yaml_str(text)?,
            EntrySource::File(path) => Scenario::load(path)?,
        };
        overrides.apply(&mut scenario)?;
        Ok(scenario)
    }
}

/// Where an entry comes from, as an error says it.
fn source_shown(source: &EntrySource) -> String {
    match source {
        EntrySource::Builtin(_) => "a bundled scenario".to_owned(),
        EntrySource::File(path) => path.display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_and_costs_read_back_from_their_names() {
        for tag in Tag::ALL {
            assert_eq!(tag.as_str().parse::<Tag>().unwrap(), tag);
            assert_eq!(tag.to_string().to_uppercase().parse::<Tag>().unwrap(), tag);
            let json = serde_json::to_string(&tag).unwrap();
            assert_eq!(json, format!("\"{tag}\""));
        }
        assert!("smoky".parse::<Tag>().is_err());
        for cost in [Cost::Small, Cost::Medium, Cost::Large] {
            assert_eq!(cost.as_str().parse::<Cost>().unwrap(), cost);
        }
        assert!("huge".parse::<Cost>().is_err());
        assert_eq!(Cost::of_size(256, 3_600_000), Cost::Small);
        assert_eq!(Cost::of_size(256, 86_400_000), Cost::Medium);
        assert_eq!(Cost::of_size(20_480, 86_400_000), Cost::Large);
    }

    #[test]
    fn a_header_is_the_comment_at_the_top() {
        let (tags, cost) = header(
            "# A scenario.\n#\n# tags: Smoke, faults,\n# cost: large\nname: x\n# tags: scale\n",
        )
        .unwrap();
        assert_eq!(tags, BTreeSet::from([Tag::Smoke, Tag::Faults]));
        assert_eq!(cost, Some(Cost::Large));
        let (tags, cost) = header("\n\nname: x\n").unwrap();
        assert!(tags.is_empty() && cost.is_none());
        let error = header("# tags: smoke, nightly\n").unwrap_err();
        assert!(
            error.to_string().contains("\"nightly\" is no tag"),
            "{error}"
        );
    }

    #[test]
    fn overrides_are_empty_by_default_and_read_from_toml() {
        assert!(Overrides::default().is_empty());
        let read: Overrides = toml::from_str(
            "seed = \"0x10\"\nhorizon_ms = 60000\ncluster = { preset = \"tiny\" }\n\
             cycle_interval_ms = 5000\nfault_multiplier_bp = 20000\n",
        )
        .unwrap();
        assert_eq!(read.seed, Some(Seed::new(16)));
        assert_eq!(read.fault_multiplier_bp, Some(20_000));
        assert!(!read.is_empty());
        assert!(toml::from_str::<Overrides>("speed = 2\n").is_err());
        assert_eq!(read.with_seed(Seed::new(1)).seed, Some(Seed::new(1)));
    }
}
