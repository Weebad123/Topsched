//! The linter and the lock report exactly what is wrong with the real
//! schema, and nothing else.
//!
//! `schema_discipline.rs` and `schema_lock.rs` test each rule on small
//! fixtures. Here the rules meet the API itself: `topology.proto` and
//! `workload.proto` are broken one way at a time, and the full report of
//! the linter, and of the lock against the committed `schema.lock`, must
//! be exactly the one finding or violation meant, word for word. A rule
//! that also fired somewhere else in the real files, or that went quiet
//! on them, fails here.

mod schema;

use std::collections::BTreeSet;
use std::path::Path;

use prost_types::FileDescriptorSet;
use schema::{api, check_lock, compile, lint, lock_lines, LockReport, PACKAGE};

const FILES: [&str; 3] = [
    "topsched/v1/common.proto",
    "topsched/v1/topology.proto",
    "topsched/v1/workload.proto",
];
const TOPOLOGY: &str = "topsched/v1/topology.proto";
const WORKLOAD: &str = "topsched/v1/workload.proto";

fn crate_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn source(file: &str) -> String {
    std::fs::read_to_string(crate_dir().join("proto").join(file)).unwrap()
}

fn lock() -> String {
    std::fs::read_to_string(crate_dir().join("schema.lock")).unwrap()
}

/// The API with each `(file, from, to)` applied; every `from` must be in
/// its file exactly once.
fn broken(edits: &[(&str, &str, &str)]) -> FileDescriptorSet {
    let texts: Vec<(String, String)> = FILES
        .iter()
        .map(|name| {
            let mut text = source(name);
            for (file, from, to) in edits {
                if file == name {
                    assert_eq!(
                        text.matches(from).count(),
                        1,
                        "{from:?} is not in {file} once"
                    );
                    text = text.replacen(from, to, 1);
                }
            }
            ((*name).to_owned(), text)
        })
        .collect();
    let borrowed: Vec<(&str, &str)> = texts
        .iter()
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect();
    compile(&borrowed)
}

fn lint_of(edits: &[(&str, &str, &str)]) -> Vec<String> {
    lint(&broken(edits), PACKAGE)
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn lock_of(edits: &[(&str, &str, &str)]) -> LockReport {
    check_lock(&lock(), &broken(edits), PACKAGE)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

// ---------------------------------------------------------------------
// The baseline
// ---------------------------------------------------------------------

#[test]
fn the_api_compiled_from_its_sources_is_the_api_the_build_compiled() {
    // The harness compiles the files itself; it must see what the build
    // saw, or the tests below would test something else.
    let fds = broken(&[]);
    let names = |fds: &FileDescriptorSet| -> Vec<String> {
        fds.file
            .iter()
            .filter(|file| file.package() == PACKAGE)
            .map(|file| file.name().to_owned())
            .collect()
    };
    let built: Vec<String> = names(&api())
        .into_iter()
        .filter(|n| FILES.contains(&n.as_str()))
        .collect();
    assert_eq!(names(&fds), built);
    assert_eq!(lock_lines(&fds, PACKAGE), lock_lines(&api(), PACKAGE));
    assert_eq!(lint_of(&[]), Vec::<String>::new());
    assert_eq!(lock_of(&[]), LockReport::default());
}

#[test]
fn the_lock_records_every_element_of_the_api_once_and_nothing_else() {
    let lock = lock();
    let body: Vec<&str> = lock
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    let unique: BTreeSet<&str> = body.iter().copied().collect();
    assert_eq!(unique.len(), body.len(), "a line is in the lock twice");
    let expected = lock_lines(&api(), PACKAGE);
    let expected: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    assert_eq!(unique, expected);

    // Measured, by kind and file.
    let count = |kind: &str, file: &str| {
        body.iter()
            .filter(|line| line.starts_with(&format!("{kind}\t")))
            .filter(|line| {
                let name = line.split('\t').nth(1).unwrap();
                // Fields and values by the message or enum they are in.
                let owner = name.rsplit_once('.').map_or(name, |(owner, _)| owner);
                lock.lines().any(|other| {
                    other.ends_with(&format!("\t{file}"))
                        && (other.split('\t').nth(1) == Some(name)
                            || other.split('\t').nth(1) == Some(owner))
                })
            })
            .count()
    };
    let mut summary = Vec::new();
    for file in &FILES[1..] {
        let messages = count("message", file);
        let fields = count("field", file);
        let enums = count("enum", file);
        let values = count("value", file);
        summary.push(format!(
            "{file}: {messages} messages, {fields} fields, {enums} enums, {values} values"
        ));
        assert!(
            messages > 0 && fields > 0 && enums > 0 && values > 0,
            "{file}"
        );
    }
    println!("schema.lock: {} lines; {}", body.len(), summary.join("; "));
}

// ---------------------------------------------------------------------
// The linter, on the real files
// ---------------------------------------------------------------------

#[test]
fn a_float_in_the_real_schema_is_reported_with_its_unit_and_nothing_else() {
    assert_eq!(
        lint_of(&[(
            TOPOLOGY,
            "  uint64 memory_mib = 2;\n  // NVLink",
            "  double memory_mib = 2;\n  // NVLink"
        )]),
        strings(&[
            "NO_FLOAT topsched.v1.GpuSpec.memory_mib: a double field: use an integer in the \
             field's unit",
            "UNIT_TYPE topsched.v1.GpuSpec.memory_mib: a field in mebibytes (`_mib`) is uint64, \
             not double",
        ])
    );
}

#[test]
fn a_missing_comment_in_the_real_schema_is_reported_alone() {
    assert_eq!(
        lint_of(&[(
            WORKLOAD,
            "  // The queue it waits in.\n  string queue_id = 4;",
            "  string queue_id = 4;"
        )]),
        strings(&["COMMENTS topsched.v1.Workload.queue_id: the field has no leading comment"])
    );
    // A oneof's comment counts too.
    assert_eq!(
        lint_of(&[(
            TOPOLOGY,
            "  // What the end is.\n  oneof kind {",
            "  oneof kind {"
        )]),
        strings(&["COMMENTS topsched.v1.Endpoint.kind: the oneof has no leading comment"])
    );
}

#[test]
fn an_enum_value_without_its_prefix_is_reported() {
    assert_eq!(
        lint_of(&[(TOPOLOGY, "KNOWN_GPU_MODEL_B300 = 5;", "GPU_B300 = 5;")]),
        strings(&["ENUM_VALUE_PREFIX topsched.v1.KnownGpuModel.GPU_B300: enum values start with KNOWN_GPU_MODEL_"])
    );
}

#[test]
fn a_map_in_the_real_schema_is_reported_and_its_entry_is_not() {
    assert_eq!(
        lint_of(&[(
            TOPOLOGY,
            "  // Free-form labels, sorted by key, each key once.\n  repeated Label labels = 5;",
            "  // Free-form labels.\n  map<string, string> labels = 5;",
        )]),
        strings(&[
            "NO_MAP topsched.v1.Domain.labels: a map field: use a repeated field of entries, sorted \
             by key",
        ])
    );
}

#[test]
fn a_time_without_its_unit_or_an_id_of_the_wrong_type_is_reported() {
    assert_eq!(
        lint_of(&[(TOPOLOGY, "uint64 since_ms = 5;", "uint64 since_at = 5;")]),
        strings(&[
            "UNIT_SUFFIX topsched.v1.HealthRecord.since_at: `at` is a quantity without the core's \
             unit: end the name in `_ms`, `_mbps`, `_mib` or `_bp`",
        ])
    );
    assert_eq!(
        lint_of(&[(WORKLOAD, "  // The workload's ID.\n  string id = 1;", "  // The workload's ID.\n  uint64 id = 1;")]),
        strings(&[
            "ID_TYPE topsched.v1.Workload.id: an ID is a string (a name ID) or a uint32 (a numeric \
             ID), not uint64",
        ])
    );
}

#[test]
fn a_well_known_type_in_the_real_schema_is_reported_at_the_import_and_the_field() {
    assert_eq!(
        lint_of(&[
            (
                WORKLOAD,
                "import \"topsched/v1/topology.proto\";",
                "import \"topsched/v1/topology.proto\";\nimport \"google/protobuf/timestamp.proto\";",
            ),
            (WORKLOAD, "uint64 submitted_at_ms = 12;", "google.protobuf.Timestamp submitted_at = 12;"),
        ]),
        strings(&[
            "NO_WELL_KNOWN_TYPES topsched.v1.Workload.submitted_at: holds google.protobuf.Timestamp: \
             times and durations are uint64 milliseconds",
            "NO_WELL_KNOWN_TYPES topsched/v1/workload.proto: imports \
             google/protobuf/timestamp.proto: times and durations are uint64 milliseconds",
        ])
    );
}

#[test]
fn an_option_line_in_the_real_schema_is_reported() {
    assert_eq!(
        lint_of(&[(
            TOPOLOGY,
            "package topsched.v1;",
            "package topsched.v1;\n\noption java_multiple_files = true;"
        )]),
        strings(&[
            "NO_OPTIONS topsched/v1/topology.proto: the file sets options: options are set only \
             where the code generator needs them, and prost needs none",
        ])
    );
}

// ---------------------------------------------------------------------
// The lock, on the real files and the committed lock
// ---------------------------------------------------------------------

#[test]
fn removing_a_real_field_needs_it_reserved_by_number_and_by_name() {
    let removed = (
        WORKLOAD,
        "  // Its priority class.\n  string priority_class = 5;\n",
        "",
    );
    assert_eq!(
        lock_of(&[removed]),
        LockReport {
            violations: strings(&[
                "field topsched.v1.Workload.priority_class was removed without reserving it: \
                 reserve number 5 and name \"priority_class\"",
            ]),
            new_lines: Vec::new(),
        }
    );
    let reserved = (
        WORKLOAD,
        "  // Its priority class.\n  string priority_class = 5;\n",
        "  reserved 5;\n  reserved \"priority_class\";\n",
    );
    assert_eq!(lock_of(&[reserved]), LockReport::default());
}

#[test]
fn renumbering_retyping_or_changing_the_presence_of_a_real_field_is_refused() {
    let cases = [
        (
            (TOPOLOGY, "  // The NUMA node the GPU is attached to, from 0 to 255.\n  uint32 numa_node = 6;", "  // The NUMA node the GPU is attached to, from 0 to 255.\n  uint32 numa_node = 9;"),
            "field topsched.v1.Gpu.numa_node was renumbered from 6 to 9",
        ),
        (
            (TOPOLOGY, "uint32 rail_id = 3;", "uint64 rail_id = 3;"),
            "field topsched.v1.Nic.rail_id changed from `singular uint32 -` to `singular uint64 -`",
        ),
        (
            (TOPOLOGY, "optional uint32 parent_id = 3;", "uint32 parent_id = 3;"),
            "field topsched.v1.Domain.parent_id changed from `optional uint32 -` to `singular \
             uint32 -`",
        ),
        (
            (TOPOLOGY, "ExplicitTopology explicit = 2;", "GeneratorSpec explicit = 2;"),
            "field topsched.v1.TopologySpec.explicit changed from `singular message \
             .topsched.v1.ExplicitTopology oneof kind` to `singular message \
             .topsched.v1.GeneratorSpec oneof kind`",
        ),
    ];
    for (edit, violation) in cases {
        assert_eq!(
            lock_of(&[edit]),
            LockReport {
                violations: strings(&[violation]),
                new_lines: Vec::new(),
            },
            "{edit:?}"
        );
    }
}

#[test]
fn renumbering_or_renaming_a_real_enum_value_is_refused() {
    assert_eq!(
        lock_of(&[(TOPOLOGY, "HEALTH_STATE_BURN_IN = 6;", "HEALTH_STATE_BURN_IN = 7;")]),
        LockReport {
            violations: strings(&["enum value topsched.v1.HealthState.HEALTH_STATE_BURN_IN was renumbered from 6 to 7"]),
            new_lines: Vec::new(),
        }
    );
    assert_eq!(
        lock_of(&[(
            TOPOLOGY,
            "HEALTH_STATE_BURN_IN = 6;",
            "HEALTH_STATE_BURNING_IN = 6;"
        )]),
        LockReport {
            violations: strings(&[
                "enum value topsched.v1.HealthState.HEALTH_STATE_BURN_IN was removed and its \
                 number 6 reused by HEALTH_STATE_BURNING_IN",
            ]),
            new_lines: strings(&["value\t.topsched.v1.HealthState.HEALTH_STATE_BURNING_IN\t6"]),
        }
    );
}

#[test]
fn adding_to_the_real_schema_is_new_lines_only() {
    assert_eq!(
        lock_of(&[(
            WORKLOAD,
            "  uint64 submitted_at_ms = 12;\n}",
            "  uint64 submitted_at_ms = 12;\n  // Labels.\n  repeated Label labels = 13;\n}",
        )]),
        LockReport {
            violations: Vec::new(),
            new_lines: strings(&[
                "field\t.topsched.v1.Workload.labels\t13\trepeated\tmessage .topsched.v1.Label\t-"
            ]),
        }
    );
}

#[test]
fn deleting_or_moving_a_real_message_is_refused_once() {
    // Its fields go with it, and are not reported one by one.
    let tenant = "// An organization that owns projects and queues.\nmessage Tenant {\n  // The tenant's ID.\n  string id = 1;\n  // A name for people.\n  string display_name = 2;\n}\n";
    assert_eq!(
        lock_of(&[(WORKLOAD, tenant, "")]),
        LockReport {
            violations: strings(&["message topsched.v1.Tenant was deleted or renamed"]),
            new_lines: Vec::new(),
        }
    );
    // To another file: the FILE rules call that breaking.
    assert_eq!(
        lock_of(&[(WORKLOAD, tenant, ""), (TOPOLOGY, "// ---------------------------------------------------------------------\n// Health\n", &format!("{tenant}\n// ---------------------------------------------------------------------\n// Health\n"))]),
        LockReport {
            violations: strings(&[
                "message topsched.v1.Tenant moved from topsched/v1/workload.proto to \
                 topsched/v1/topology.proto",
            ]),
            new_lines: Vec::new(),
        }
    );
}
