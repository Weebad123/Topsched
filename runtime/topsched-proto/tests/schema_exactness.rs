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

/// Every file of the API, in the order the build compiles them.
const FILES: [&str; 6] = [
    "topsched/v1/admin.proto",
    "topsched/v1/common.proto",
    "topsched/v1/scheduler.proto",
    "topsched/v1/state.proto",
    "topsched/v1/topology.proto",
    "topsched/v1/workload.proto",
];
const ADMIN: &str = "topsched/v1/admin.proto";
const SCHEDULER: &str = "topsched/v1/scheduler.proto";
const STATE: &str = "topsched/v1/state.proto";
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
    for file in FILES {
        let messages = count("message", file);
        let fields = count("field", file);
        let enums = count("enum", file);
        let values = count("value", file);
        let rpcs = body
            .iter()
            .filter(|line| line.starts_with("rpc\t"))
            .filter(|line| {
                let service = line.split('\t').nth(1).unwrap().rsplit_once('.').unwrap().0;
                body.contains(&format!("service\t{service}\t{file}").as_str())
            })
            .count();
        summary.push(format!(
            "{file}: {messages} messages, {fields} fields, {enums} enums, {values} values, \
             {rpcs} RPCs"
        ));
        assert!(messages > 0, "{file}");
        // The files of services hold services; the others hold types.
        let serves = [ADMIN, SCHEDULER].contains(&file);
        assert_eq!(rpcs > 0, serves, "{file}");
        assert_eq!(enums > 0 && values > 0, !serves, "{file}");
    }
    // Every file is in the lock, once.
    for file in FILES {
        assert!(body.contains(&format!("file\t{file}").as_str()), "{file}");
    }
    assert_eq!(
        body.iter()
            .filter(|line| line.starts_with("file\t"))
            .count(),
        FILES.len()
    );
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
    let window = "// Capacity in a domain that is free until a known time.\nmessage BackfillWindow {\n  // The domain with free capacity.\n  uint32 domain_id = 1;\n  // When the capacity must be handed back.\n  uint64 free_until_ms = 2;\n  // How many GPUs are free.\n  uint32 gpus = 3;\n}\n";
    assert_eq!(
        lock_of(&[(STATE, window, "")]),
        LockReport {
            violations: strings(&["message topsched.v1.BackfillWindow was deleted or renamed"]),
            new_lines: Vec::new(),
        }
    );
    // To another file: the FILE rules call that breaking.
    let health =
        "// ---------------------------------------------------------------------\n// Health\n";
    assert_eq!(
        lock_of(&[
            (STATE, window, ""),
            (TOPOLOGY, health, &format!("{window}\n{health}")),
        ]),
        LockReport {
            violations: strings(&[
                "message topsched.v1.BackfillWindow moved from topsched/v1/state.proto to \
                 topsched/v1/topology.proto",
            ]),
            new_lines: Vec::new(),
        }
    );
}

// ---------------------------------------------------------------------
// The services, in the real files
// ---------------------------------------------------------------------

const WATCH_NOTICES: &str =
    "rpc WatchNotices(WatchNoticesRequest) returns (stream WatchNoticesResponse);";
const TRIGGER_CYCLE: &str = "rpc TriggerCycle(TriggerCycleRequest) returns (TriggerCycleResponse);";

#[test]
fn changing_how_a_real_rpc_streams_is_refused() {
    // A stream that becomes one answer.
    assert_eq!(
        lock_of(&[(
            SCHEDULER,
            WATCH_NOTICES,
            "rpc WatchNotices(WatchNoticesRequest) returns (WatchNoticesResponse);",
        )]),
        LockReport {
            violations: strings(&[
                "RPC topsched.v1.SchedulerService.WatchNotices changed from \
                 .topsched.v1.WatchNoticesRequest .topsched.v1.WatchNoticesResponse \
                 server-streaming to .topsched.v1.WatchNoticesRequest \
                 .topsched.v1.WatchNoticesResponse unary",
            ]),
            new_lines: Vec::new(),
        }
    );
    // One answer that becomes a stream, and a request that becomes one.
    assert_eq!(
        lock_of(&[(
            ADMIN,
            TRIGGER_CYCLE,
            "rpc TriggerCycle(stream TriggerCycleRequest) returns (stream TriggerCycleResponse);",
        )]),
        LockReport {
            violations: strings(&["RPC topsched.v1.AdminService.TriggerCycle changed from \
                 .topsched.v1.TriggerCycleRequest .topsched.v1.TriggerCycleResponse unary to \
                 .topsched.v1.TriggerCycleRequest .topsched.v1.TriggerCycleResponse \
                 bidi-streaming",]),
            new_lines: Vec::new(),
        }
    );
    // The linter has no quarrel with either: only the lock knows what was
    // published.
    assert_eq!(
        lint_of(&[(
            SCHEDULER,
            WATCH_NOTICES,
            "rpc WatchNotices(WatchNoticesRequest) returns (WatchNoticesResponse);",
        )]),
        Vec::<String>::new()
    );
}

#[test]
fn removing_or_renaming_a_real_rpc_is_refused_once() {
    let rpc = "  // Asks for a cycle as soon as the scheduler's minimum gap allows.\n  rpc TriggerCycle(TriggerCycleRequest) returns (TriggerCycleResponse);\n";
    // Its messages stay: only the RPC is gone.
    assert_eq!(
        lock_of(&[(ADMIN, rpc, "")]),
        LockReport {
            violations: strings(&[
                "RPC topsched.v1.AdminService.TriggerCycle was deleted or renamed"
            ]),
            new_lines: Vec::new(),
        }
    );
    // Renamed: the old one is gone and the new one is new.
    assert_eq!(
        lock_of(&[(
            ADMIN,
            TRIGGER_CYCLE,
            "rpc RunCycle(TriggerCycleRequest) returns (TriggerCycleResponse);",
        )]),
        LockReport {
            violations: strings(&[
                "RPC topsched.v1.AdminService.TriggerCycle was deleted or renamed"
            ]),
            new_lines: strings(&[
                "rpc\t.topsched.v1.AdminService.RunCycle\t.topsched.v1.TriggerCycleRequest\t\
                 .topsched.v1.TriggerCycleResponse\tunary"
            ]),
        }
    );
    // And the linter wants the renamed RPC's messages named after it.
    assert_eq!(
        lint_of(&[(
            ADMIN,
            TRIGGER_CYCLE,
            "rpc RunCycle(TriggerCycleRequest) returns (TriggerCycleResponse);",
        )]),
        strings(&[
            "RPC_REQUEST_STANDARD_NAME topsched.v1.AdminService.RunCycle: takes \
             topsched.v1.TriggerCycleRequest, not topsched.v1.RunCycleRequest",
            "RPC_RESPONSE_STANDARD_NAME topsched.v1.AdminService.RunCycle: returns \
             topsched.v1.TriggerCycleResponse, not topsched.v1.RunCycleResponse",
        ])
    );
}

#[test]
fn a_real_rpc_that_answers_with_a_shared_type_is_reported_and_refused() {
    // The shortcut the conventions rule out: a stream of the type itself.
    let edit = [(
        SCHEDULER,
        WATCH_NOTICES,
        "rpc WatchNotices(WatchNoticesRequest) returns (stream NoticeEvent);",
    )];
    assert_eq!(
        lint_of(&edit),
        strings(&[
            "RPC_RESPONSE_STANDARD_NAME topsched.v1.SchedulerService.WatchNotices: returns \
             topsched.v1.NoticeEvent, not topsched.v1.WatchNoticesResponse",
        ])
    );
    assert_eq!(
        lock_of(&edit),
        LockReport {
            violations: strings(&[
                "RPC topsched.v1.SchedulerService.WatchNotices changed from \
                 .topsched.v1.WatchNoticesRequest .topsched.v1.WatchNoticesResponse \
                 server-streaming to .topsched.v1.WatchNoticesRequest .topsched.v1.NoticeEvent \
                 server-streaming",
            ]),
            new_lines: Vec::new(),
        }
    );
}

#[test]
fn removing_or_moving_a_real_service_is_refused() {
    let start = source(ADMIN)
        .find("// The scheduler, as operators")
        .unwrap();
    let service = source(ADMIN)[start..].to_owned();
    let report = lock_of(&[(ADMIN, &service, "")]);
    // The service, then each of its RPCs: an RPC has no home without it.
    assert_eq!(
        report.violations[0],
        "service topsched.v1.AdminService was deleted or renamed"
    );
    assert_eq!(report.violations.len(), 14, "{:#?}", report.violations);
    assert!(report.violations[1..]
        .iter()
        .all(|line| line.starts_with("RPC topsched.v1.AdminService.")
            && line.ends_with(" was deleted or renamed")));
    assert_eq!(report.new_lines, Vec::<String>::new());
}

#[test]
fn an_import_a_real_file_stops_using_is_reported() {
    // state.proto uses common.proto for `Reason` alone, in two places.
    let edit = [
        (
            STATE,
            "  repeated Reason top_reasons = 9;",
            "  repeated string top_reasons = 9;",
        ),
        (STATE, "    Reason reason = 3;", "    string reason = 3;"),
    ];
    assert_eq!(
        lint_of(&edit),
        strings(&[
            "IMPORT_USED topsched/v1/state.proto: imports topsched/v1/common.proto and uses \
             nothing it declares",
        ])
    );
}
