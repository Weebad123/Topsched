//! The surface of `topsched-sim`: what its prelude holds, and that the
//! facade holds nothing else.
//!
//! * **Surface stability.** Every name the prelude lists is named
//!   here, in [`surface!`], so that taking one out of the prelude or
//!   renaming it fails to compile; and the prelude's source is read
//!   and held against that list, so that adding one without naming it
//!   here fails a test. The example of the crate's documentation is
//!   run here too: no violation, and all twenty jobs finished.
//! * **Facade hygiene.** The root of the crate and the prelude hold no
//!   function, type, trait or implementation; the prelude has exactly
//!   one glob; no name of it shadows one of the runtime's prelude; and
//!   `cargo doc --no-deps` has nothing to warn of.
//!
//! The file compiles and passes with the default features and with
//! `--no-default-features`:
//!
//! ```text
//! cargo test -p topsched-sim --test prelude_surface
//! cargo test -p topsched-sim --test prelude_surface --no-default-features
//! ```

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use topsched_sim::{MEMBER_CRATES, VERSION};

/// Names items of the prelude: a module `$module` that imports each
/// from the prelude by name, and a module beside it that imports each
/// again through two globs at once — this crate's names and the
/// runtime's prelude. A name that is not in the prelude does not
/// compile in the first; a name that the runtime's prelude also has,
/// for another thing, is ambiguous in the second and does not compile
/// there.
macro_rules! surface {
    ($module:ident, $unshadowed:ident: $($name:ident),* $(,)?) => {
        #[allow(unused_imports)]
        mod $module {
            pub use topsched_sim::prelude::{$($name),*};
        }

        #[allow(unused_imports)]
        mod $unshadowed {
            mod both {
                pub use super::super::$module::*;
                pub use topsched_sim::runtime::prelude::*;
            }
            pub use self::both::{$($name),*};
        }
    };
}

// Every explicit item of the prelude, in the order the prelude lists
// them.
surface! { named, unshadowed:
    // The testkit: seeds and randomness.
    ReproLine,
    Rng,
    Seed,
    // The testkit: what is drawn.
    FaultEvent,
    FaultModel,
    FaultPlan,
    LogUniform,
    OccupancyPattern,
    SizeDist,
    WorkloadDist,
    // The testkit: invariants, golden files, the harness.
    Golden,
    minimise,
    minimise_scenario,
    Failure,
    PropertyRun,
    InvariantSet,
    Severity,
    StateSubject,
    StoreSubject,
    TraceSubject,
    Violation,
    // The runtime's fixtures.
    ClusterPreset,
    TenancyPreset,
    // The runtime's event log.
    Event,
    EventLog,
    // The simulator: a scenario.
    ArrivalPattern,
    ClusterSource,
    FaultSource,
    JobModelConfig,
    PolicySource,
    Scenario,
    TenancySource,
    WorkloadSource,
    // The simulator: running, reporting, replaying, comparing.
    Comparison,
    ComparisonReport,
    Variant,
    SimEvent,
    Sample,
    Summary,
    ReplayFile,
    Replayer,
    SimReport,
    Observer,
    Runner,
    SimResult,
    SimError,
    // This crate: the catalog, the suites and the gate.
    Baseline,
    Gate,
    GateReport,
    MetricSpec,
    Tolerance,
    Catalog,
    CatalogEntry,
    Overrides,
    Tag,
    run_suite,
    Suite,
    SuiteEntry,
    SuiteResult,
}

// The items behind `studies`, in the order the prelude lists them.
#[cfg(feature = "studies")]
surface! { named_studies, unshadowed_studies:
    // The capacity studies.
    CapacityReport,
    CapacityStudy,
    Slo,
    // The sweeps.
    Axis,
    Grid,
    Sweep,
    SweepReport,
    XAxis,
}

// ---------------------------------------------------------------------
// Reading the sources
// ---------------------------------------------------------------------

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: impl AsRef<Path>) -> String {
    let path = path.as_ref();
    std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn source(name: &str) -> String {
    read(crate_dir().join(name))
}

/// `source` without its comments: every line from its `//` on.
fn code(source: &str) -> String {
    source
        .lines()
        .map(|line| line.find("//").map_or(line, |at| &line[..at]))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The names a list of imports brings in: `A, b::C, D as E` gives
/// `A`, `C` and `E`.
fn names(list: &str) -> Vec<String> {
    list.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| {
            let name = item.rsplit(" as ").next().unwrap_or(item);
            name.rsplit("::").next().unwrap_or(name).trim().to_owned()
        })
        .collect()
}

/// A re-export of the prelude.
#[derive(Debug, PartialEq, Eq)]
struct Export {
    /// The path it is taken from, without the names.
    from: String,
    names: Vec<String>,
    /// The aliases among the names: `(alias, what it stands for)`.
    aliases: Vec<(String, String)>,
    glob: bool,
    studies: bool,
}

/// The `pub use` statements of `code`, in order.
fn exports(code: &str) -> Vec<Export> {
    let mut found = Vec::new();
    let mut rest = code;
    while let Some(at) = rest.find("pub use ") {
        let before = &rest[..at];
        let statement = &rest[at + "pub use ".len()..];
        let end = statement.find(';').expect("a `pub use` ends in `;`");
        let body: String = statement[..end]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        // An attribute on the statement is on the line before it.
        let attribute = before.trim_end().lines().next_back().unwrap_or("").trim();
        let studies = attribute == r#"#[cfg(feature = "studies")]"#;
        let (from, list) = match body.split_once("::{") {
            Some((from, list)) => (from.to_owned(), list.trim_end_matches('}').to_owned()),
            None => match body.rsplit_once("::") {
                Some((from, name)) => (from.to_owned(), name.to_owned()),
                None => (String::new(), body.clone()),
            },
        };
        let glob = list.trim() == "*";
        let aliases = list
            .split(',')
            .filter_map(|item| item.split_once(" as "))
            .map(|(item, alias)| (alias.trim().to_owned(), item.trim().to_owned()))
            .collect();
        found.push(Export {
            from,
            names: if glob { Vec::new() } else { names(&list) },
            aliases,
            glob,
            studies,
        });
        rest = &statement[end..];
    }
    found
}

/// The names of the `surface!` lists of this file: those of every
/// build, and those behind `studies`.
fn named_here() -> (Vec<String>, Vec<String>) {
    let code = code(&source("tests/prelude_surface.rs"));
    let (mut always, mut studies) = (Vec::new(), Vec::new());
    let mut rest = code.as_str();
    // The invocations, not the definition; and spelt in two parts, so
    // that this line is not taken for one.
    let invocation = concat!("surface", "! {");
    while let Some(at) = rest.find(invocation) {
        let before = rest[..at]
            .trim_end()
            .lines()
            .next_back()
            .unwrap_or("")
            .trim();
        let body = &rest[at + invocation.len()..];
        let end = body.find('}').expect("an invocation ends in `}`");
        let (_, list) = body[..end]
            .split_once(':')
            .expect("the modules, then the names");
        if before == r#"#[cfg(feature = "studies")]"# {
            studies.extend(names(list));
        } else {
            always.extend(names(list));
        }
        rest = &body[end..];
    }
    (always, studies)
}

/// Whether `line` is one `grep -nE "^\s*(pub\s+)?(fn|struct|enum|impl|trait)\b"`
/// prints.
fn is_logic(line: &str) -> bool {
    let rest = line.trim_start();
    let rest = match rest.strip_prefix("pub") {
        Some(after) if after.starts_with(char::is_whitespace) => after.trim_start(),
        _ => rest,
    };
    ["fn", "struct", "enum", "impl", "trait"]
        .iter()
        .any(|keyword| {
            rest.strip_prefix(keyword).is_some_and(|after| {
                !after
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_alphanumeric() || next == '_')
            })
        })
}

#[test]
fn the_parsers_read_every_form() {
    let text = "
// pub use not::this;
pub use a::b::*;
pub use c::{D, e::F, G as SimG};
#[cfg(feature = \"studies\")]
pub use crate::sweep::{
    Grid,
    Sweep,
};
pub use h::I; // nor this: pub use j::K;
";
    let found = exports(&code(text));
    assert_eq!(found.len(), 4);
    assert!(found[0].glob && found[0].from == "a::b" && found[0].names.is_empty());
    assert_eq!(found[1].names, ["D", "F", "SimG"]);
    assert_eq!(found[1].aliases, [("SimG".to_owned(), "G".to_owned())]);
    assert!(!found[1].studies && !found[1].glob);
    assert_eq!(
        (found[2].from.as_str(), found[2].studies),
        ("crate::sweep", true)
    );
    assert_eq!(found[2].names, ["Grid", "Sweep"]);
    assert_eq!(
        (found[3].from.as_str(), &found[3].names),
        ("h", &vec!["I".to_owned()])
    );

    for line in [
        "fn main() {}",
        "pub fn run()",
        "    pub  struct A;",
        "\tenum B {}",
        "impl A {}",
        "impl<T> A<T> {}",
        "pub trait C {}",
        "fn",
    ] {
        assert!(is_logic(line), "{line:?}");
    }
    for line in [
        "//! fn main() {}",
        "/// impl A {}",
        "pub use a::fn_like;",
        "pub mod traits;",
        "pub const IMPLS: u8 = 0;",
        "function()",
        "implement",
        "pubfn x()",
        "pub(crate) fn x()",
        "",
    ] {
        assert!(!is_logic(line), "{line:?}");
    }
}

// ---------------------------------------------------------------------
// Surface stability
// ---------------------------------------------------------------------

#[test]
fn this_file_names_every_explicit_item_of_the_prelude() {
    let exports = exports(&code(&source("src/prelude.rs")));
    let listed = |studies: bool| -> Vec<String> {
        exports
            .iter()
            .filter(|export| !export.glob && export.studies == studies)
            .flat_map(|export| export.names.iter().cloned())
            .collect()
    };
    let (always, studies) = (listed(false), listed(true));
    let (named, named_studies) = named_here();

    // No name twice, in the prelude or here.
    let distinct: BTreeSet<&String> = always.iter().chain(&studies).collect();
    assert_eq!(
        distinct.len(),
        always.len() + studies.len(),
        "a name is listed twice"
    );
    let distinct: BTreeSet<&String> = named.iter().chain(&named_studies).collect();
    assert_eq!(distinct.len(), named.len() + named_studies.len());

    // All of them, and no other: 100 % of the explicit items.
    let set = |names: &[String]| names.iter().cloned().collect::<BTreeSet<_>>();
    let missing: Vec<_> = set(&always).difference(&set(&named)).cloned().collect();
    assert!(
        missing.is_empty(),
        "in the prelude and not named here: {missing:?}"
    );
    let missing: Vec<_> = set(&studies)
        .difference(&set(&named_studies))
        .cloned()
        .collect();
    assert!(
        missing.is_empty(),
        "behind `studies` and not named here: {missing:?}"
    );
    assert_eq!(set(&named), set(&always));
    assert_eq!(set(&named_studies), set(&studies));
    // And in the prelude's order, so that the two are read side by side.
    assert_eq!(named, always);
    assert_eq!(named_studies, studies);
    println!(
        "prelude: {} explicit items, {} of them named here ({} more behind `studies`, {} named)",
        always.len(),
        named.len(),
        studies.len(),
        named_studies.len(),
    );

    // What the layer agreed on is there, by its real name.
    for name in [
        // The testkit.
        "Seed",
        "Rng",
        "ReproLine",
        "PropertyRun",
        "Failure",
        "minimise",
        "minimise_scenario",
        "InvariantSet",
        "Violation",
        "Severity",
        "Golden",
        "WorkloadDist",
        "FaultModel",
        "FaultPlan",
        "FaultEvent",
        "OccupancyPattern",
        // The simulator.
        "Scenario",
        "ClusterSource",
        "WorkloadSource",
        "ArrivalPattern",
        "JobModelConfig",
        "Runner",
        "Observer",
        "SimResult",
        "SimReport",
        "Summary",
        "Replayer",
        "ReplayFile",
        "Comparison",
        "ComparisonReport",
        "SimError",
    ] {
        assert!(
            always.iter().any(|listed| listed == name),
            "no {name} in the prelude"
        );
    }
    assert_eq!(always.len(), 59);

    // Each comes from where it is defined: a member crate or the
    // runtime, never by way of another prelude.
    for export in exports.iter().filter(|export| !export.glob) {
        let root = export.from.split("::").next().unwrap();
        assert!(
            [
                "topsched_testkit",
                "topsched_simulator",
                "topsched_runtime",
                "crate"
            ]
            .contains(&root),
            "{}",
            export.from
        );
        assert!(!export.from.ends_with("prelude"), "{}", export.from);
        // What is behind `studies` is this crate's own.
        assert_eq!(
            export.studies,
            export.studies && root == "crate",
            "{}",
            export.from
        );
    }
    // The names of the catalog, the suites and the gate have landed:
    // in the prelude, from their modules.
    for name in [
        "Catalog",
        "Suite",
        "SuiteResult",
        "Baseline",
        "Gate",
        "GateReport",
    ] {
        assert!(always.iter().any(|listed| listed == name), "no {name}");
        assert!(
            source("src/prelude.rs").contains(&format!("`{name}`")),
            "{name}"
        );
    }
    // Those of the studies are behind their feature, and nowhere else.
    for name in [
        "Sweep",
        "Grid",
        "SweepReport",
        "CapacityStudy",
        "Slo",
        "CapacityReport",
    ] {
        assert!(studies.iter().any(|listed| listed == name), "no {name}");
        assert!(
            !always.iter().any(|listed| listed == name),
            "{name} is not gated"
        );
        assert!(
            source("src/prelude.rs").contains(&format!("`{name}`")),
            "{name}"
        );
    }
    assert_eq!(studies.len(), 8);
}

#[test]
fn every_alias_is_crate_prefixed_and_documented() {
    let prelude = source("src/prelude.rs");
    let aliases: Vec<(String, String)> = exports(&code(&prelude))
        .into_iter()
        .flat_map(|export| {
            let root = export.from.split("::").next().unwrap_or("").to_owned();
            export
                .aliases
                .into_iter()
                .map(move |(alias, _)| (alias, root.clone()))
        })
        .collect();
    for (alias, root) in &aliases {
        let prefix = match root.as_str() {
            "topsched_simulator" => "Sim",
            "topsched_testkit" => "Testkit",
            other => panic!("an alias for a name of {other}: {alias}"),
        };
        assert!(
            alias.starts_with(prefix),
            "{alias} is of {root}: `{prefix}…`"
        );
        // In the table of the module's documentation.
        assert!(
            prelude.contains(&format!("//! | `{alias}` |")),
            "{alias} is not documented"
        );
    }
    // The documentation has the table and the rule either way.
    assert!(prelude.contains("//! # Aliases"));
    assert!(prelude.contains("No name is shadowed silently"));
    if aliases.is_empty() {
        assert!(prelude.contains("//! | (none) |"));
    }
    // That no name shadows one of the runtime's prelude is checked by
    // the compiler: the modules `unshadowed` of `surface!` import every
    // name through this crate's names and the runtime's prelude at
    // once, which is an error for a name both have for different
    // things.
}

/// The glob of the prelude beside the glob of `std::collections`: every
/// name of either is still what it was.
mod beside_the_standard_collections {
    #![allow(unused_imports, deprecated)]
    use std::collections::*;
    use topsched_sim::prelude::*;

    #[test]
    fn the_glob_works_beside_the_standard_collections() {
        // Every public name of `std::collections`: none is ambiguous.
        let mut map: BTreeMap<WorkloadId, Seed> = BTreeMap::new();
        map.insert("w".parse().unwrap(), Seed::new(1));
        let set: BTreeSet<GpuId> = [GpuId::new(1)].into();
        let heap: BinaryHeap<u64> = [Seed::new(3).get()].into();
        let hash: HashMap<String, ClusterPreset> =
            [("tiny".to_owned(), ClusterPreset::Tiny)].into();
        let hashes: HashSet<u32> = [ClusterPreset::Tiny.gpu_count()].into();
        let list: LinkedList<Severity> = [Severity::Safety].into();
        let deque: VecDeque<DurationMs> = [DurationMs::from_millis(1)].into();
        let _: Option<TryReserveError> = None;
        let _: Bound<u8> = Bound::Unbounded;
        let _: Option<btree_map::Entry<'_, u8, u8>> = None;
        let _: Option<btree_set::Iter<'_, u8>> = None;
        let _: Option<binary_heap::Iter<'_, u8>> = None;
        let _: Option<hash_map::Entry<'_, u8, u8>> = None;
        let _: Option<hash_set::Iter<'_, u8>> = None;
        let _: Option<linked_list::Iter<'_, u8>> = None;
        let _: Option<vec_deque::Iter<'_, u8>> = None;
        assert_eq!(
            (
                map.len(),
                set.len(),
                heap.len(),
                hash.len(),
                hashes.len(),
                list.len(),
                deque.len()
            ),
            (1, 1, 1, 1, 1, 1, 1)
        );
        // And the prelude's own, from each of its parts: the core, the
        // runtime, the testkit and the simulator.
        let _: Option<(Timestamp, MemoryStore, Rng, Scenario, Runner, SimError)> = None;
        assert_eq!(hash["tiny"], ClusterPreset::Tiny);
    }
}

/// The example of the crate's documentation, with nothing but the
/// prelude.
mod the_example {
    use topsched_sim::prelude::*;

    fn scenario() -> Scenario {
        let workloads = WorkloadSource::Synthetic {
            dist: WorkloadDist {
                training_bp: 10_000,
                size: SizeDist::Pow2 {
                    min_exp: 0,
                    max_exp: 1,
                    weights: vec![1, 1],
                },
                runtime_ms: LogUniform::new(60_000, 300_000),
                spares_bp: 0,
                ..WorkloadDist::default()
            },
            arrivals: ArrivalPattern::Poisson {
                mean_gap_ms: 60_000,
            },
            count: Some(20),
        };
        let mut scenario = Scenario::new(
            "twenty-small-jobs",
            Seed::new(42),
            60 * 60 * 1_000,
            ClusterSource::Preset(ClusterPreset::Tiny),
            workloads,
        );
        scenario.tenancy = TenancySource::Preset(TenancyPreset::Standard);
        scenario.faults = FaultSource::None;
        scenario
    }

    #[test]
    fn the_documented_example_runs_with_no_violation_and_all_twenty_jobs_finished() {
        // The crate's documentation has this scenario, word for word.
        let lib = super::source("src/lib.rs");
        for line in [
            "use topsched_sim::prelude::*;",
            "ClusterSource::Preset(ClusterPreset::Tiny),",
            "scenario.tenancy = TenancySource::Preset(TenancyPreset::Standard);",
            "scenario.faults = FaultSource::None;",
            "arrivals: ArrivalPattern::Poisson { mean_gap_ms: 60_000 },",
            "count: Some(20),",
            "60 * 60 * 1_000,",
            "let result: SimResult = Runner::new(scenario)?.run()?;",
            "assert!(result.violations.is_empty());",
            "assert_eq!((counters.submitted, counters.completed), (20, 20));",
        ] {
            assert!(
                lib.contains(&format!("//! {line}")) || lib.contains(line),
                "{line}"
            );
        }
        // It uses the prelude and nothing else of the crate.
        let example: Vec<&str> = lib
            .lines()
            .skip_while(|line| *line != "//! ```")
            .skip(1)
            .take_while(|line| *line != "//! ```")
            .collect();
        assert!(
            example.len() > 30,
            "the example is the first block of the crate's doc"
        );
        let uses: Vec<&&str> = example
            .iter()
            .filter(|line| line.contains("use "))
            .collect();
        assert_eq!(uses, [&"//! use topsched_sim::prelude::*;"]);
        assert!(example
            .iter()
            .all(|line| !line.contains("topsched_sim::") || uses.contains(&line)));

        let scenario = scenario();
        scenario.validate().unwrap();
        assert_eq!(scenario.horizon_ms, 3_600_000);
        let result: SimResult = Runner::new(scenario.clone()).unwrap().run().unwrap();
        // No violation: of the state, of the store, or of liveness.
        assert_eq!(result.violations, Vec::<Violation>::new());
        assert!(result.summary.counters.invariant_checks >= 1);
        // All twenty arrived, ran and finished, within the hour.
        let counters = &result.summary.counters;
        assert_eq!((counters.submitted, counters.rejected), (20, 0));
        assert_eq!(counters.completed, 20);
        assert_eq!(result.outcomes.len(), 20);
        assert!(result.outcomes.iter().all(|outcome| outcome.completed));
        assert!(result.outcomes.iter().all(|outcome| outcome.gpus <= 2));
        assert!(counters.faults.is_empty() && counters.failures.is_empty());
        assert_eq!(result.end_ms, 3_600_000);
        assert!(result.summary.conservation.holds());
        println!(
            "example: {} submitted, {} completed, {} violations, {} events, last job over at {} s",
            counters.submitted,
            counters.completed,
            result.violations.len(),
            result.event_count,
            result.outcomes.iter().map(|o| o.finished_ms).max().unwrap() / 1_000,
        );
        // The same seed, the same run: and it replays.
        let again = Runner::new(scenario.clone()).unwrap().run().unwrap();
        assert_eq!(again.event_log, result.event_log);
        Replayer::verify(&ReplayFile::new(&scenario, &result).unwrap()).unwrap();
    }
}

// ---------------------------------------------------------------------
// Facade hygiene
// ---------------------------------------------------------------------

#[test]
fn the_facade_contains_no_logic() {
    // What `grep -nE "^\s*(pub\s+)?(fn|struct|enum|impl|trait)\b"
    // src/lib.rs src/prelude.rs` prints: nothing.
    for name in ["src/lib.rs", "src/prelude.rs"] {
        let text = source(name);
        let found: Vec<String> = text
            .lines()
            .enumerate()
            .filter(|(_, line)| is_logic(line))
            .map(|(number, line)| format!("{name}:{}:{line}", number + 1))
            .collect();
        assert_eq!(found, Vec::<String>::new());
        // Nor anything else that does something: only re-exports,
        // modules, constants and attributes.
        for line in code(&text)
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            let allowed = [
                "pub use ",
                "pub mod ",
                "pub const ",
                "#![",
                "#[cfg(feature = ",
                // The README, as a module of doc tests.
                "#[cfg(all(doctest, feature = ",
            ];
            let continues = line.ends_with([',', ';']) || line == "};";
            assert!(
                allowed.iter().any(|start| line.starts_with(start)) || continues,
                "{name}: {line}"
            );
        }
    }
    // The modules are declared, the studies behind their feature; each
    // begins with its documentation.
    let lib = code(&source("src/lib.rs"));
    for (module, studies) in [
        ("catalog", false),
        ("suites", false),
        ("baseline", false),
        ("sweep", true),
        ("capacity", true),
    ] {
        let declaration = format!("pub mod {module};");
        let at = lib
            .find(&declaration)
            .unwrap_or_else(|| panic!("no {declaration}"));
        let gated = lib[..at]
            .trim_end()
            .ends_with(r#"#[cfg(feature = "studies")]"#);
        assert_eq!(gated, studies, "{module}");
        let file = source(&format!("src/{module}.rs"));
        assert!(file.starts_with("//! "), "{module} has no doc comment");
    }
    assert!(lib.contains("pub mod prelude;"));
}

#[test]
fn the_prelude_has_exactly_one_glob() {
    let prelude = code(&source("src/prelude.rs"));
    let globs: Vec<&str> = prelude.lines().filter(|line| line.contains('*')).collect();
    assert_eq!(globs, ["pub use topsched_runtime::prelude::*;"]);
    // It is the first re-export of the file.
    let exports = exports(&prelude);
    assert!(exports[0].glob);
    assert_eq!(exports[0].from, "topsched_runtime::prelude");
    assert_eq!(exports.iter().filter(|export| export.glob).count(), 1);
    // And the root of the crate has none.
    assert!(!code(&source("src/lib.rs")).contains('*'));
}

#[test]
fn the_root_is_the_member_crates_the_runtime_and_two_constants() {
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    assert_eq!(MEMBER_CRATES, ["topsched-testkit", "topsched-simulator"]);
    // The re-exports, in dependency order, each with a doc comment of
    // one line.
    let lib = source("src/lib.rs");
    let lines: Vec<&str> = lib.lines().collect();
    let mut found = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some(rest) = line.strip_prefix("pub use ") {
            found.push(rest.trim_end_matches(';'));
            assert!(
                lines[index - 1].starts_with("/// "),
                "{line} has no doc comment"
            );
            assert!(
                !lines[index - 2].starts_with("///"),
                "{line}: more than one line"
            );
        }
    }
    assert_eq!(
        found,
        [
            "topsched_testkit as testkit",
            "topsched_simulator as simulator",
            "topsched_runtime as runtime",
        ]
    );
    // They are the crates they say: the same items by either path.
    let seed: topsched_sim::testkit::Seed = topsched_sim::prelude::Seed::new(7);
    assert_eq!(seed.get(), 7);
    let _: Option<topsched_sim::simulator::runner::Runner> = None::<topsched_sim::prelude::Runner>;
    let _: Option<topsched_sim::runtime::prelude::MemoryStore> =
        None::<topsched_sim::prelude::MemoryStore>;
    assert_eq!(topsched_sim::testkit::VERSION, VERSION);
    assert_eq!(topsched_sim::runtime::VERSION, VERSION);

    // The members are the facade's dependencies, with the runtime; and
    // the dependency runs testkit -> simulator, not back.
    let dependencies = |manifest: &str| -> Vec<String> {
        manifest
            .split("\n[")
            .find(|section| section.starts_with("dependencies]"))
            .unwrap_or("")
            .lines()
            .skip(1)
            .filter(|line| !line.trim_start().starts_with('#'))
            .filter_map(|line| line.split_once(" = "))
            .map(|(name, _)| name.trim().to_owned())
            .filter(|name| name.starts_with("topsched-"))
            .collect()
    };
    let manifest = source("Cargo.toml");
    assert_eq!(
        dependencies(&manifest),
        ["topsched-testkit", "topsched-simulator", "topsched-runtime"]
    );
    let simulation = crate_dir().join("..");
    let of = |name: &str| dependencies(&read(simulation.join(name).join("Cargo.toml")));
    assert!(of("topsched-simulator").contains(&"topsched-testkit".to_owned()));
    assert!(!of("topsched-testkit")
        .iter()
        .any(|name| name == "topsched-simulator"));
    assert!(!of("topsched-testkit")
        .iter()
        .any(|name| name == "topsched-sim"));
    assert!(!of("topsched-simulator")
        .iter()
        .any(|name| name == "topsched-sim"));

    // The package and its features.
    assert!(manifest.contains("name = \"topsched-sim\""));
    assert!(manifest.contains("\ndescription = \""));
    assert!(manifest.contains("\ndefault = [\"studies\"]"));
    assert!(manifest.contains("\nstudies = []"));

    // The crate's documentation says what it is asked to say.
    for said in [
        "# The layer",
        "| `topsched-testkit` | [`testkit`] |",
        "| `topsched-simulator` | [`simulator`] |",
        "testkit → simulator",
        "# Features",
        "| `studies` | on |",
        "# What this crate adds",
        "only *compose* the member crates",
        "# Reproducing a run",
        "`TOPSCHED_SEED`",
        "# Example",
    ] {
        assert!(
            lib.contains(said),
            "the crate's documentation lacks {said:?}"
        );
    }
    for attribute in [
        "#![forbid(unsafe_code)]",
        "#![deny(missing_docs)]",
        "#![deny(rustdoc::broken_intra_doc_links)]",
        "#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]",
        "#![warn(clippy::all)]",
    ] {
        assert!(lib.contains(attribute), "{attribute}");
    }
}

#[test]
fn cargo_doc_reports_no_warning() {
    // With the features this test was built with.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut command = Command::new(cargo);
    command
        .current_dir(crate_dir())
        .args(["doc", "--no-deps", "-p", "topsched-sim", "--color", "never"])
        .env("RUSTDOCFLAGS", "-D warnings");
    if !cfg!(feature = "studies") {
        command.arg("--no-default-features");
    }
    let output = command.output().expect("cargo runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let warnings: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("warning") || line.starts_with("error"))
        .collect();
    println!(
        "cargo doc --no-deps ({} features): {} warnings",
        if cfg!(feature = "studies") {
            "default"
        } else {
            "no default"
        },
        warnings.len()
    );
    assert!(output.status.success(), "cargo doc failed:\n{stderr}");
    assert_eq!(warnings, Vec::<&str>::new(), "\n{stderr}");
    assert!(
        stderr.contains("Generated") || stderr.contains("Finished"),
        "{stderr}"
    );
}
