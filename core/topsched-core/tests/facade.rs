//! Facade hygiene: what `topsched-core` exposes, and that it exposes it
//! on purpose.
//!
//! These tests read the crate's own sources and manifests, so that a
//! glob re-export, an accidental new prelude name, a name collision or a
//! member crate out of dependency order fails here rather than in a
//! review.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use topsched_core::{MEMBER_CRATES, VERSION};

/// The names of the prelude, by the member crate each comes from. Adding
/// to or taking from the prelude means changing this list too.
const PRELUDE: [(&str, &[&str]); 7] = [
    (
        "topsched_model",
        &[
            // IDs.
            "AllocationId",
            "DomainId",
            "GpuId",
            "LinkId",
            "NicId",
            "NodeId",
            "PlaneId",
            "PriorityClassName",
            "ProjectId",
            "QueueId",
            "RailId",
            "ReservationId",
            "SwitchId",
            "TenantId",
            "WorkloadId",
            // Time and counters.
            "Attempt",
            "DurationMs",
            "Epoch",
            "Revision",
            "Timestamp",
            // GPUs and levels.
            "GpuModel",
            "GpuSelector",
            "GpuSlice",
            "GpuSpec",
            "TopologyLevel",
            // Workloads.
            "Collective",
            "CommProfile",
            "ParallelDim",
            "ParallelismShape",
            "RoleSet",
            "Workload",
            "WorkloadKind",
            // Constraints.
            "Constraints",
            "LifecyclePolicy",
            "PlacementBias",
            "Preferences",
            "SparePolicy",
            // Tenancy.
            "PriorityClass",
            "Queue",
            "Quota",
            "Tenant",
            // Allocations and reservations.
            "Allocation",
            "AllocationState",
            "Reservation",
            "ReservationState",
            // Reasons, health and the error.
            "Reason",
            "ReasonCode",
            "ReasonTrail",
            "ComponentRef",
            "HealthRecord",
            "HealthState",
            "ModelError",
        ],
    ),
    (
        "topsched_topology",
        &[
            "Topology",
            "TopologyBuilder",
            "TopologyError",
            "DualPlaneParams",
            "FabricParams",
            "FatTreeParams",
            "GeneratorSpec",
            "HgxSuperpodParams",
            "Nvl72SuParams",
        ],
    ),
    (
        "topsched_index",
        &[
            "ClusterSnapshot",
            "Delta",
            "DeltaBatch",
            "DeltaError",
            "IndexConfig",
            "IndexError",
        ],
    ),
    (
        "topsched_perfmodel",
        &["PerfContext", "PerfError", "PerfParams", "StepEstimate"],
    ),
    (
        "topsched_placement",
        &[
            "Budget",
            "GangPlacement",
            "PlacementConfig",
            "PlacementError",
            "PlacementOutcome",
            "Placer",
            "ReplicaPlacer",
            "Weights",
        ],
    ),
    (
        "topsched_admission",
        &[
            "AdmissionConfig",
            "AdmissionError",
            "PendingEntry",
            "PriorityRegistry",
            "QueueRegistry",
            "QueueState",
            "QuotaLedger",
            "RunningEntry",
            "UsageHistory",
        ],
    ),
    (
        "topsched_cycle",
        &[
            "CarryState",
            "Clock",
            "CommitUnit",
            "CycleError",
            "CycleInputs",
            "CycleOutput",
            "DecisionKind",
            "DecisionRecord",
            "FixedClock",
            "ManualClock",
            "Notice",
            "PolicyConfig",
            "PolicyRegistry",
            "PolicySet",
            "QueueOp",
            "Scheduler",
            "Signal",
            "apply_queue_ops",
        ],
    ),
];

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn source(name: &str) -> String {
    read(&crate_dir().join("src").join(name))
}

/// `source` without its comments: doc comments and plain ones, whole
/// lines and trailing.
fn code(source: &str) -> String {
    source
        .lines()
        .map(|line| line.split("//").next().unwrap_or("").trim_end())
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// One re-exported name: where it comes from and what it is called here.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Export {
    /// The first segment of the path: the crate.
    krate: String,
    /// The item's name in its own crate.
    original: String,
    /// The name it is re-exported under.
    exported: String,
}

/// Every name the `pub use` statements of `code` re-export.
fn exports(code: &str) -> Vec<Export> {
    let mut found = Vec::new();
    // Attributes end without a semicolon and would run into what follows.
    let code: String = code
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    for statement in code.split(';') {
        let statement = statement.split_whitespace().collect::<Vec<_>>().join(" ");
        let Some(path) = statement.strip_prefix("pub use ") else {
            continue;
        };
        let krate = path.split("::").next().unwrap().trim().to_owned();
        let (prefix, items) = match path.split_once('{') {
            Some((prefix, rest)) => {
                let inner = rest.strip_suffix('}').expect("a closed brace");
                assert!(!inner.contains('{'), "nested braces in `{statement}`");
                (prefix, inner.split(',').map(str::trim).collect::<Vec<_>>())
            }
            None => match path.rsplit_once("::") {
                Some((prefix, last)) => (prefix, vec![last.trim()]),
                None => ("", vec![path.trim()]),
            },
        };
        assert!(
            !prefix.trim().is_empty() || items.len() == 1,
            "unexpected `{statement}`"
        );
        for item in items.into_iter().filter(|item| !item.is_empty()) {
            let (original, exported) = match item.split_once(" as ") {
                Some((original, alias)) => (original.trim(), alias.trim()),
                None => (item, item),
            };
            found.push(Export {
                krate: krate.split(' ').next().unwrap().to_owned(),
                original: original.to_owned(),
                exported: exported.to_owned(),
            });
        }
    }
    found
}

/// The `topsched-*` packages named under `[dependencies]` in `manifest`.
fn member_dependencies(manifest: &str) -> BTreeSet<String> {
    let mut inside = false;
    let mut found = BTreeSet::new();
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            inside = line == "[dependencies]";
        } else if inside {
            if let Some((name, _)) = line.split_once('=') {
                let name = name.trim();
                if name.starts_with("topsched-") {
                    found.insert(name.to_owned());
                }
            }
        }
    }
    found
}

// ---------------------------------------------------------------------
// The parsers themselves
// ---------------------------------------------------------------------

#[test]
fn the_export_parser_reads_every_form() {
    let parsed = exports(&code(
        "//! pub use not::Code;\n\
         pub use a_crate as short; // trailing\n\
         pub use b_crate::Single;\n\
         pub use c_crate::deep::{\n    One, Two as Other,\n};\n\
         use private::Thing;\n\
         pub mod prelude;\n",
    ));
    let triple = |krate: &str, original: &str, exported: &str| Export {
        krate: krate.into(),
        original: original.into(),
        exported: exported.into(),
    };
    assert_eq!(
        parsed,
        vec![
            triple("a_crate", "a_crate", "short"),
            triple("b_crate", "Single", "Single"),
            triple("c_crate", "One", "One"),
            triple("c_crate", "Two", "Other"),
        ]
    );
}

#[test]
fn the_manifest_parser_reads_only_the_dependencies() {
    let manifest = "[package]\nname = \"topsched-x\"\n\n[dependencies]\n\
                    topsched-model = { path = \"../topsched-model\" }\nserde = \"1\"\n\n\
                    [dev-dependencies]\ntopsched-cycle = { path = \"../topsched-cycle\" }\n";
    assert_eq!(
        member_dependencies(manifest),
        BTreeSet::from(["topsched-model".to_owned()])
    );
}

// ---------------------------------------------------------------------
// The crate root
// ---------------------------------------------------------------------

#[test]
fn version_is_the_package_version() {
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    assert!(!VERSION.is_empty());
    let parts: Vec<&str> = VERSION.split('.').collect();
    assert_eq!(parts.len(), 3, "{VERSION} is not major.minor.patch");
    assert!(parts[..2].iter().all(|part| part.parse::<u32>().is_ok()));
}

#[test]
fn member_crates_are_the_seven_in_the_documented_order() {
    assert_eq!(
        MEMBER_CRATES,
        [
            "topsched-model",
            "topsched-topology",
            "topsched-index",
            "topsched-perfmodel",
            "topsched-placement",
            "topsched-admission",
            "topsched-cycle",
        ]
    );
    let distinct: BTreeSet<&str> = MEMBER_CRATES.into_iter().collect();
    assert_eq!(distinct.len(), MEMBER_CRATES.len());
}

#[test]
fn member_crates_are_exactly_the_dependencies_of_the_facade() {
    let manifest = read(&crate_dir().join("Cargo.toml"));
    let members: BTreeSet<String> = MEMBER_CRATES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(member_dependencies(&manifest), members);

    // And the facade depends on nothing else at all.
    let mut inside = false;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            inside = line == "[dependencies]";
        } else if inside && !line.is_empty() {
            assert!(
                line.starts_with("topsched-"),
                "the facade depends on something outside the core layer: {line}"
            );
        }
    }
}

#[test]
fn member_crates_are_listed_in_dependency_order() {
    for (position, member) in MEMBER_CRATES.iter().enumerate() {
        let manifest = read(&crate_dir().join("..").join(member).join("Cargo.toml"));
        assert!(
            manifest.contains(&format!("name = \"{member}\"")),
            "{member} is not the package in its directory"
        );
        let earlier: BTreeSet<&str> = MEMBER_CRATES[..position].iter().copied().collect();
        for dependency in member_dependencies(&manifest) {
            assert!(
                earlier.contains(dependency.as_str()),
                "{member} depends on {dependency}, which is not before it in MEMBER_CRATES"
            );
        }
    }
}

#[test]
fn member_crates_share_the_version_of_the_facade() {
    for member in MEMBER_CRATES {
        let manifest = read(&crate_dir().join("..").join(member).join("Cargo.toml"));
        assert!(
            manifest
                .lines()
                .any(|line| line.trim() == "version.workspace = true"),
            "{member} does not take its version from the workspace"
        );
    }
}

#[test]
fn the_root_re_exports_each_member_as_a_short_module_in_order() {
    let found = exports(&code(&source("lib.rs")));
    let expected: Vec<Export> = MEMBER_CRATES
        .iter()
        .map(|member| {
            let krate = member.replace('-', "_");
            Export {
                exported: krate.strip_prefix("topsched_").unwrap().to_owned(),
                original: krate.clone(),
                krate,
            }
        })
        .collect();
    assert_eq!(found, expected);
}

#[test]
fn every_root_re_export_has_a_one_line_doc_comment() {
    let lib = source("lib.rs");
    let lines: Vec<&str> = lib.lines().collect();
    let mut seen = 0;
    for (index, line) in lines.iter().enumerate() {
        if !line.starts_with("pub use ") {
            continue;
        }
        seen += 1;
        assert!(
            lines[index - 1].starts_with("/// "),
            "`{line}` has no doc comment"
        );
        assert!(
            !lines[index - 2].starts_with("///"),
            "the doc comment of `{line}` is longer than one line"
        );
    }
    assert_eq!(seen, MEMBER_CRATES.len());
}

#[test]
fn the_crate_doc_has_the_layer_map_the_direction_and_the_guarantees() {
    let lib = source("lib.rs");
    let doc: String = lib
        .lines()
        .filter_map(|line| line.strip_prefix("//!"))
        .collect::<Vec<_>>()
        .join("\n");
    for member in MEMBER_CRATES {
        let rows = doc
            .lines()
            .filter(|line| line.contains(&format!("`{member}`")))
            .count();
        assert_eq!(rows, 1, "{member} needs exactly one line in the layer map");
    }
    assert!(
        doc.contains("model → topology → index → perfmodel → placement → admission → cycle"),
        "the dependency direction is missing"
    );
    for guarantee in ["No I/O", "No async", "No clock", "Deterministic"] {
        assert!(
            doc.contains(guarantee),
            "the doc does not promise: {guarantee}"
        );
    }
}

#[test]
fn the_crate_attributes_match_the_rest_of_the_layer() {
    let lib = source("lib.rs");
    for attribute in [
        "#![forbid(unsafe_code)]",
        "#![deny(missing_docs)]",
        "#![deny(rustdoc::broken_intra_doc_links)]",
        "#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]",
        "#![warn(clippy::all)]",
    ] {
        assert!(lib.contains(attribute), "missing {attribute}");
        let member = read(&crate_dir().join("../topsched-model/src/lib.rs"));
        assert!(member.contains(attribute), "the model has no {attribute}");
    }
}

#[test]
fn the_facade_contains_no_logic() {
    for file in ["lib.rs", "prelude.rs"] {
        let code = code(&source(file));
        for line in code.lines() {
            let line = line.trim();
            let allowed = line.starts_with("pub use ")
                || line.starts_with("pub mod ")
                || line.starts_with("pub const ")
                || line.starts_with("#![")
                // The inside of a braced `use` or of the array of names.
                || line.ends_with(',')
                || line == "};"
                || line == "];";
            assert!(allowed, "{file} holds more than re-exports: `{line}`");
            if line.starts_with("#![") {
                continue;
            }
            for keyword in [
                "fn ",
                "impl ",
                "struct ",
                "enum ",
                "trait ",
                "macro_rules",
                "unsafe",
            ] {
                assert!(
                    !line.contains(keyword),
                    "{file} defines something: `{line}`"
                );
            }
        }
    }
    let files: BTreeSet<String> = fs::read_dir(crate_dir().join("src"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(
        files,
        BTreeSet::from(["lib.rs".to_owned(), "prelude.rs".to_owned()])
    );
}

#[test]
fn there_are_no_glob_re_exports_anywhere() {
    for file in ["lib.rs", "prelude.rs"] {
        let code = code(&source(file));
        for statement in code.split(';') {
            let statement = statement.trim();
            if statement.starts_with("pub use ") || statement.starts_with("use ") {
                assert!(!statement.contains('*'), "{file} has a glob: `{statement}`");
            }
        }
        for export in exports(&code) {
            assert_ne!(
                export.exported, "*",
                "{file} has a glob from {}",
                export.krate
            );
            assert_ne!(export.exported, "self", "{file} re-exports a whole module");
        }
    }
}

// ---------------------------------------------------------------------
// The prelude
// ---------------------------------------------------------------------

#[test]
fn the_prelude_is_exactly_the_agreed_list() {
    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for export in exports(&code(&source("prelude.rs"))) {
        found
            .entry(export.krate)
            .or_default()
            .insert(export.exported);
    }
    let expected: BTreeMap<String, BTreeSet<String>> = PRELUDE
        .iter()
        .map(|(krate, names)| {
            let names: BTreeSet<String> = names.iter().map(|name| (*name).to_owned()).collect();
            ((*krate).to_owned(), names)
        })
        .collect();
    for (krate, names) in &expected {
        let have = found.get(krate).cloned().unwrap_or_default();
        let missing: Vec<_> = names.difference(&have).collect();
        let extra: Vec<_> = have.difference(names).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "{krate}: missing {missing:?}, not agreed {extra:?}"
        );
    }
    assert_eq!(
        found.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "the prelude takes from a crate that is not a member"
    );
}

#[test]
fn the_agreed_list_has_the_expected_size() {
    let sizes: Vec<usize> = PRELUDE.iter().map(|(_, names)| names.len()).collect();
    assert_eq!(sizes, [52, 9, 6, 4, 8, 9, 18]);
    assert_eq!(sizes.iter().sum::<usize>(), 106);
}

#[test]
fn the_prelude_takes_from_the_members_in_dependency_order() {
    let order: Vec<String> = MEMBER_CRATES.iter().map(|m| m.replace('-', "_")).collect();
    let mut last = 0;
    for export in exports(&code(&source("prelude.rs"))) {
        let position = order
            .iter()
            .position(|krate| *krate == export.krate)
            .unwrap_or_else(|| panic!("{} is not a member crate", export.krate));
        assert!(
            position >= last,
            "{} of {} is listed after a later crate's names",
            export.exported,
            export.krate
        );
        last = position;
    }
    assert_eq!(
        last,
        order.len() - 1,
        "the prelude takes nothing from the cycle"
    );
}

#[test]
fn no_two_prelude_names_collide() {
    let mut owner: BTreeMap<String, String> = BTreeMap::new();
    for export in exports(&code(&source("prelude.rs"))) {
        if let Some(first) = owner.insert(export.exported.clone(), export.krate.clone()) {
            panic!(
                "`{}` is re-exported from both {first} and {}",
                export.exported, export.krate
            );
        }
    }
    // Not case-insensitively either: `Queue` and `queue` side by side
    // would be a trap.
    let folded: BTreeSet<String> = owner.keys().map(|name| name.to_lowercase()).collect();
    assert_eq!(folded.len(), owner.len());
}

#[test]
fn every_alias_is_crate_prefixed_and_documented() {
    let prelude = source("prelude.rs");
    for export in exports(&code(&prelude)) {
        if export.exported == export.original {
            continue;
        }
        // `topsched_index` gives the prefix `Index`.
        let stem = export.krate.strip_prefix("topsched_").unwrap();
        let prefix = format!("{}{}", stem[..1].to_uppercase(), &stem[1..]);
        assert_eq!(
            export.exported,
            format!("{prefix}{}", export.original),
            "an alias must be the crate's name before the item's"
        );
        assert!(
            prelude
                .lines()
                .any(|line| line.trim_start().starts_with("//") && line.contains(&export.exported)),
            "the alias {} is not documented",
            export.exported
        );
    }
}

#[test]
fn names_the_members_share_stay_out_of_the_prelude() {
    // `FULL_SHARE_BP` is exported by three members, and not with one
    // type; the model's `Result` would shadow the standard one.
    let _: u32 = topsched_core::index::FULL_SHARE_BP;
    let _: u32 = topsched_core::placement::FULL_SHARE_BP;
    let _: u64 = topsched_core::admission::FULL_SHARE_BP;
    let names: BTreeSet<String> = exports(&code(&source("prelude.rs")))
        .into_iter()
        .map(|export| export.exported)
        .collect();
    for shared in ["FULL_SHARE_BP", "Result", "prelude"] {
        assert!(
            !names.contains(shared),
            "{shared} must not be in the prelude"
        );
    }
}

#[test]
fn the_prelude_holds_no_internal_helpers() {
    let names: BTreeSet<String> = exports(&code(&source("prelude.rs")))
        .into_iter()
        .map(|export| export.exported)
        .collect();
    for helper in [
        "CapacityIndex",
        "HealthView",
        "RailIndex",
        "BandwidthLedger",
        "Overlay",
        "Beam",
        "MapScratch",
        "FilterSet",
        "OrderedQueues",
        "ReservationPlanner",
        "PreemptionPlanner",
        "ResizeScratch",
        "SplitMix64",
        "DetRng",
    ] {
        assert!(!names.contains(helper), "{helper} is an internal helper");
    }
}

#[test]
fn the_prelude_documents_itself() {
    let prelude = source("prelude.rs");
    let doc: String = prelude
        .lines()
        .filter_map(|line| line.strip_prefix("//!"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(doc.contains("What belongs here"));
    assert!(doc.contains("Internal helpers do not belong here"));
    assert!(doc.contains("No glob re-exports"));
    // The one name that is not at its crate's root is noted where it is
    // re-exported.
    let note = prelude
        .lines()
        .position(|line| {
            line.starts_with("//") && line.contains("`apply_queue_ops` is not exported")
        })
        .expect("the note on apply_queue_ops");
    let export = prelude
        .lines()
        .position(|line| line.contains("decisions::apply_queue_ops"))
        .expect("the re-export of apply_queue_ops");
    assert!(note < export && export - note <= 3);
}

#[test]
fn a_glob_of_the_prelude_leaves_the_standard_names_alone() {
    #[allow(unused_imports)]
    use topsched_core::prelude::*;

    // None of these would compile, or mean the same, if the prelude
    // shadowed `Result`, `Option`, `Vec`, `String` or `Box`.
    fn parse(text: &str) -> Result<u32, std::num::ParseIntError> {
        text.parse()
    }
    let boxed: Box<Option<Vec<String>>> = Box::new(Some(vec![String::from("x")]));
    assert_eq!(parse("7"), Ok(7));
    assert_eq!(boxed.as_ref().as_ref().map(Vec::len), Some(1));
}

// ---------------------------------------------------------------------
// The purity the crate documentation promises
// ---------------------------------------------------------------------

fn rust_files(dir: &Path, into: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, into);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            into.push(path);
        }
    }
}

#[test]
fn no_member_crate_does_io_awaits_or_reads_a_clock() {
    let forbidden = [
        "std::fs",
        "std::net",
        "std::io",
        "std::env",
        "std::process",
        "std::thread",
        "SystemTime",
        "Instant",
        "async fn",
        ".await",
        "tokio",
        "thread_rng",
        "println!",
    ];
    let mut checked = 0;
    for member in MEMBER_CRATES.iter().copied().chain(["topsched-core"]) {
        let mut files = Vec::new();
        rust_files(&crate_dir().join("..").join(member).join("src"), &mut files);
        assert!(!files.is_empty(), "{member} has no sources");
        for file in files {
            let text = read(&file);
            // Unit tests at the end of a file may do what the crate may not.
            let shipped = text.split("#[cfg(test)]").next().unwrap();
            for (number, line) in code(shipped).lines().enumerate() {
                for word in forbidden {
                    assert!(
                        !line.contains(word),
                        "{}: non-comment line {} uses {word}: `{}`",
                        file.display(),
                        number + 1,
                        line.trim()
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 50, "only {checked} files were checked");
}

#[test]
fn no_member_crate_depends_on_a_runtime_or_a_clock() {
    for member in MEMBER_CRATES {
        let manifest = read(&crate_dir().join("..").join(member).join("Cargo.toml"));
        let dependencies = manifest
            .split("[dependencies]")
            .nth(1)
            .unwrap_or("")
            .split("\n[")
            .next()
            .unwrap();
        for banned in [
            "tokio",
            "async-std",
            "futures",
            "chrono",
            "time",
            "rand",
            "reqwest",
        ] {
            assert!(
                !dependencies
                    .lines()
                    .any(|line| { line.split('=').next().map(str::trim) == Some(banned) }),
                "{member} depends on {banned}"
            );
        }
    }
}
