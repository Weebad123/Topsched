//! The schema lock: no field or enum value is ever renumbered, retyped or
//! reused, and nothing the API published disappears.
//!
//! `schema.lock`, beside `Cargo.toml`, records every file, message,
//! field, enum, enum value, service and RPC of `topsched.v1`, with what
//! must not change about it. The schema is held to it:
//!
//! * a recorded field or enum value keeps its number, type, label and
//!   oneof, or is removed and reserved by number and by name;
//! * a recorded file, message, enum, service or RPC stays, in the same
//!   file, with the same request, response and streaming;
//! * anything new must be added to the lock, which is append-only: run
//!   `UPDATE_SCHEMA_LOCK=1 cargo test -p topsched-proto --test schema_lock`
//!   (or `TOPSCHED_UPDATE_SCHEMA_LOCK=1`), which appends the new lines and
//!   never touches the old.
//!
//! The lock enforces the rules of `buf breaking` with the FILE rule set
//! that matter for the wire, without buf.

mod schema;

use std::path::Path;

use schema::{api, check_lock, compile, lock_lines, LockReport, PACKAGE};

const UPDATE: &str = "TOPSCHED_UPDATE_SCHEMA_LOCK";

/// The same, under its short name.
const UPDATE_SHORT: &str = "UPDATE_SCHEMA_LOCK";

/// Whether the lock is to be updated: either name set to anything but
/// empty or `0`.
fn updating() -> bool {
    [UPDATE, UPDATE_SHORT]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty() && value != "0"))
}

const HEADER: &str = "\
# The schema lock of topsched.v1. Append-only: see tests/schema_lock.rs.
# Columns, separated by tabs:
#   file     <path>
#   message  <name>  <file>
#   field    <name>  <number>  <label>  <type>  <oneof or ->
#   enum     <name>  <file>
#   value    <name>  <number>
#   service  <name>  <file>
#   rpc      <name>  <request>  <response>  <streaming>
";

#[test]
fn the_api_keeps_to_its_lock() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("schema.lock");
    let lock = std::fs::read_to_string(&path).unwrap_or_default();
    let report = check_lock(&lock, &api(), PACKAGE);
    assert!(
        report.violations.is_empty(),
        "the schema breaks its lock; these changes break clients:\n{}",
        report.violations.join("\n")
    );
    if report.new_lines.is_empty() {
        return;
    }
    if updating() {
        let mut text = if lock.is_empty() {
            HEADER.to_owned()
        } else {
            lock.clone()
        };
        if !text.ends_with('\n') {
            text.push('\n');
        }
        for line in &report.new_lines {
            text.push_str(line);
            text.push('\n');
        }
        std::fs::write(&path, text).unwrap();
        return;
    }
    panic!(
        "the schema has elements its lock does not record. Check that they are meant to be \
         public for good, then run `{UPDATE}=1 cargo test -p topsched-proto --test schema_lock` \
         to append:\n{}",
        report.new_lines.join("\n")
    );
}

#[test]
fn the_lock_records_the_shared_types_as_published() {
    let lock =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("schema.lock")).unwrap();
    // Spot checks of what clients already rely on, written out by hand.
    for line in [
        "file\ttopsched/v1/common.proto",
        "message\t.topsched.v1.Reason\ttopsched/v1/common.proto",
        "field\t.topsched.v1.Reason.code\t1\tsingular\tenum .topsched.v1.ReasonCode\t-",
        "field\t.topsched.v1.Reason.level\t2\toptional\tenum .topsched.v1.TopologyLevel\t-",
        "field\t.topsched.v1.Reason.domain_id\t3\toptional\tuint32\t-",
        "field\t.topsched.v1.Reason.detail\t4\tsingular\tstring\t-",
        "field\t.topsched.v1.Reason.count\t5\tsingular\tuint32\t-",
        "field\t.topsched.v1.ReasonTrail.reasons\t1\trepeated\tmessage .topsched.v1.Reason\t-",
        "field\t.topsched.v1.PageInfo.total\t2\toptional\tuint64\t-",
        "value\t.topsched.v1.ReasonCode.REASON_CODE_UNSPECIFIED\t0",
        "value\t.topsched.v1.ReasonCode.REASON_CODE_TIME_BUDGET_EXCEEDED\t15",
        "value\t.topsched.v1.TopologyLevel.TOPOLOGY_LEVEL_GPU\t8",
        "value\t.topsched.v1.ErrorCode.ERROR_CODE_INTERNAL\t8",
    ] {
        assert!(
            lock.lines().any(|locked| locked == line),
            "not in the lock: {line}"
        );
    }
    assert!(lock.starts_with("# The schema lock of topsched.v1."));
}

#[test]
fn the_lock_records_the_state_types_as_published() {
    let lock =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("schema.lock")).unwrap();
    for line in [
        "file\ttopsched/v1/state.proto",
        "message\t.topsched.v1.IsolationClaim\ttopsched/v1/state.proto",
        "field\t.topsched.v1.IsolationClaim.ib_pkey\t1\tsingular\tuint32\toneof kind",
        "field\t.topsched.v1.IsolationClaim.tenant_vni\t2\tsingular\tuint32\toneof kind",
        "field\t.topsched.v1.Allocation.isolation\t7\tsingular\tmessage \
         .topsched.v1.IsolationClaim\t-",
        "field\t.topsched.v1.Allocation.state\t10\tsingular\tenum .topsched.v1.AllocationState\t-",
        "field\t.topsched.v1.RankAssignment.nic_id\t4\toptional\tuint32\t-",
        "field\t.topsched.v1.DecisionRecord.scope_domain_id\t7\toptional\tuint32\t-",
        "field\t.topsched.v1.ScoreBreakdown.terms\t1\trepeated\tmessage \
         .topsched.v1.ScoreTermValue\t-",
        "field\t.topsched.v1.ScoreBreakdown.total\t2\tsingular\tuint64\t-",
        "field\t.topsched.v1.CheckState.rejected\t3\tsingular\tmessage \
         .topsched.v1.CheckState.Rejected\toneof kind",
        "field\t.topsched.v1.Signal.admission_check\t10\tsingular\tmessage \
         .topsched.v1.Signal.AdmissionCheck\toneof kind",
        "field\t.topsched.v1.Signal.scale_replicas\t12\tsingular\tmessage \
         .topsched.v1.Signal.ScaleReplicas\toneof kind",
        "field\t.topsched.v1.Notice.warning\t6\tsingular\tmessage \
         .topsched.v1.Notice.Warning\toneof kind",
        "field\t.topsched.v1.NoticeEvent.cycle\t1\tsingular\tuint64\t-",
        "field\t.topsched.v1.NoticeEvent.seq\t2\tsingular\tuint32\t-",
        "field\t.topsched.v1.NoticeEvent.index\t3\tsingular\tuint32\t-",
        "field\t.topsched.v1.NoticeEvent.notice\t4\tsingular\tmessage .topsched.v1.Notice\t-",
        "value\t.topsched.v1.AllocationState.ALLOCATION_STATE_ROLLED_BACK\t7",
        "value\t.topsched.v1.ReservationState.RESERVATION_STATE_CANCELLED\t4",
        "value\t.topsched.v1.ScoreTerm.SCORE_TERM_PERF\t7",
        "value\t.topsched.v1.DecisionKind.DECISION_KIND_LIFECYCLE_ADVANCED\t13",
    ] {
        assert!(
            lock.lines().any(|locked| locked == line),
            "not in the lock: {line}"
        );
    }
}

#[test]
fn the_lock_records_both_services_and_every_rpc_as_published() {
    let lock =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("schema.lock")).unwrap();
    // Written out by hand: the services, where they are, and each RPC
    // with whether it streams.
    let services = [
        (
            "SchedulerService",
            "topsched/v1/scheduler.proto",
            &[
                ("SubmitWorkload", "unary"),
                ("WithdrawWorkload", "unary"),
                ("GetWorkload", "unary"),
                ("ListWorkloads", "unary"),
                ("ResizeWorkload", "unary"),
                ("PreviewPlacement", "unary"),
                ("Explain", "unary"),
                ("GetQueueStatus", "unary"),
                ("GetClusterStatus", "unary"),
                ("WatchNotices", "server-streaming"),
                ("WatchDecisions", "server-streaming"),
            ][..],
        ),
        (
            "AdminService",
            "topsched/v1/admin.proto",
            &[
                ("Bootstrap", "unary"),
                ("GetTopology", "unary"),
                ("GetTopologySpec", "unary"),
                ("GetDomain", "unary"),
                ("ListAllocations", "unary"),
                ("ListReservations", "unary"),
                ("PushSignal", "unary"),
                ("SetHealth", "unary"),
                ("InjectFault", "unary"),
                ("TriggerCycle", "unary"),
                ("GetPolicy", "unary"),
                ("SetPolicy", "unary"),
                ("GetMetrics", "unary"),
            ][..],
        ),
    ];
    let mut expected = Vec::new();
    for (service, file, rpcs) in services {
        expected.push(format!("service\t.topsched.v1.{service}\t{file}"));
        for (rpc, streaming) in rpcs {
            expected.push(format!(
                "rpc\t.topsched.v1.{service}.{rpc}\t.topsched.v1.{rpc}Request\t\
                 .topsched.v1.{rpc}Response\t{streaming}"
            ));
        }
    }
    let mut locked: Vec<&str> = lock
        .lines()
        .filter(|line| line.starts_with("service\t") || line.starts_with("rpc\t"))
        .collect();
    locked.sort_unstable();
    expected.sort_unstable();
    assert_eq!(locked, expected);
    // What the two fields the request pinned down look like on the wire.
    for line in [
        "field\t.topsched.v1.GetQueueStatusResponse.standing_bp\t3\tsingular\tuint64\t-",
        "field\t.topsched.v1.QueuedWorkload.workload_id\t1\tsingular\tstring\t-",
        "field\t.topsched.v1.QueuedWorkload.position\t2\tsingular\tuint32\t-",
        "field\t.topsched.v1.QueuedWorkload.effective_priority\t3\tsingular\tsint64\t-",
        "field\t.topsched.v1.FaultSpec.gpu_fault\t1\tsingular\tmessage \
         .topsched.v1.FaultSpec.GpuFault\toneof kind",
        "field\t.topsched.v1.FaultSpec.link_down\t2\tsingular\tmessage \
         .topsched.v1.FaultSpec.LinkDown\toneof kind",
        "field\t.topsched.v1.FaultSpec.node_down\t3\tsingular\tmessage \
         .topsched.v1.FaultSpec.NodeDown\toneof kind",
        "field\t.topsched.v1.FaultSpec.plane_down\t4\tsingular\tmessage \
         .topsched.v1.FaultSpec.PlaneDown\toneof kind",
        "field\t.topsched.v1.FaultSpec.repair_component\t5\tsingular\tmessage \
         .topsched.v1.FaultSpec.RepairComponent\toneof kind",
    ] {
        assert!(
            lock.lines().any(|locked| locked == line),
            "not in the lock: {line}"
        );
    }
}

// ---------------------------------------------------------------------
// The lock catches what it is there to catch
// ---------------------------------------------------------------------

const BASE: &str = r#"// A fixture.
syntax = "proto3";

package topsched.v1;

// M.
message M {
  // A.
  uint32 a = 1;
  // B.
  string b = 2;
  // C.
  repeated uint64 c_ms = 3;
  // D.
  optional uint32 d = 4;
  // E or F.
  oneof pick {
    // E.
    uint32 e = 5;
    // F.
    string f = 6;
  }
}

// K.
enum K {
  // Zero.
  K_UNSPECIFIED = 0;
  // One.
  K_ONE = 1;
  // Two.
  K_TWO = 2;
}

// The request of `Do`.
message DoRequest {}

// The response of `Do`.
message DoResponse {}

// S.
service DoService {
  // Do.
  rpc Do(DoRequest) returns (DoResponse);
}
"#;

fn lock_of(text: &str) -> String {
    lock_lines(&compile(&[("topsched/v1/a.proto", text)]), PACKAGE).join("\n")
}

fn report(changed: &str) -> LockReport {
    report_files(&[("topsched/v1/a.proto", changed)])
}

fn report_files(files: &[(&str, &str)]) -> LockReport {
    check_lock(&lock_of(BASE), &compile(files), PACKAGE)
}

/// `BASE` with `from` replaced by `to`, which must be in it.
fn changed(from: &str, to: &str) -> String {
    assert!(BASE.contains(from), "{from:?} is not in the base");
    BASE.replacen(from, to, 1)
}

fn violations(changed: &str) -> Vec<String> {
    report(changed).violations
}

#[test]
fn the_unchanged_schema_keeps_to_its_lock() {
    assert_eq!(report(BASE), LockReport::default());
    // Comments, and the order of declarations, are not the wire.
    let reworded = BASE.replace("// A.", "// A, reworded.");
    assert_eq!(report(&reworded), LockReport::default());
}

#[test]
fn the_lock_is_deterministic_and_reads_back() {
    let fds = compile(&[("topsched/v1/a.proto", BASE)]);
    let lines = lock_lines(&fds, PACKAGE);
    assert_eq!(lines, lock_lines(&fds, PACKAGE));
    // One line per file, message, field, enum, value, service and RPC.
    assert_eq!(lines.len(), 1 + 3 + 6 + 1 + 3 + 1 + 1);
    let lock = lines.join("\n");
    assert_eq!(check_lock(&lock, &fds, PACKAGE), LockReport::default());
    // Comments and blank lines in the lock are skipped.
    let commented = format!("# a comment\n\n{lock}\n");
    assert_eq!(check_lock(&commented, &fds, PACKAGE), LockReport::default());
    // A line it cannot read is reported, not skipped.
    let garbled = format!("{lock}\nfield\t.topsched.v1.M.z\tnot-a-number");
    assert_eq!(check_lock(&garbled, &fds, PACKAGE).violations.len(), 1);
}

#[test]
fn adding_is_new_lines_and_nothing_else() {
    let added = changed("  // B.\n", "  // G.\n  uint32 g = 7;\n  // B.\n");
    let added = added.replace(
        "  K_TWO = 2;\n",
        "  K_TWO = 2;\n  // Three.\n  K_THREE = 3;\n",
    );
    let report = report(&added);
    assert_eq!(report.violations, Vec::<String>::new());
    assert_eq!(
        report.new_lines,
        [
            "field\t.topsched.v1.M.g\t7\tsingular\tuint32\t-",
            "value\t.topsched.v1.K.K_THREE\t3",
        ]
    );
}

#[test]
fn renumbering_is_refused() {
    assert_eq!(
        violations(&changed("uint32 a = 1;", "uint32 a = 9;")),
        ["field topsched.v1.M.a was renumbered from 1 to 9"]
    );
    assert_eq!(
        violations(&changed("K_TWO = 2;", "K_TWO = 7;")),
        ["enum value topsched.v1.K.K_TWO was renumbered from 2 to 7"]
    );
    // Two fields swapping numbers is two renumberings.
    let swapped =
        changed("uint32 a = 1;", "uint32 a = 2;").replacen("string b = 2;", "string b = 1;", 1);
    assert_eq!(violations(&swapped).len(), 2);
}

#[test]
fn changing_a_type_a_label_or_a_oneof_is_refused() {
    for (from, to, says) in [
        (
            "uint32 a = 1;",
            "uint64 a = 1;",
            "from `singular uint32 -` to `singular uint64 -`",
        ),
        (
            "string b = 2;",
            "bytes b = 2;",
            "from `singular string -` to `singular bytes -`",
        ),
        (
            "repeated uint64 c_ms = 3;",
            "uint64 c_ms = 3;",
            "from `repeated uint64 -`",
        ),
        (
            "optional uint32 d = 4;",
            "uint32 d = 4;",
            "from `optional uint32 -` to `singular uint32 -`",
        ),
        (
            "uint32 a = 1;",
            "optional uint32 a = 1;",
            "to `optional uint32 -`",
        ),
    ] {
        let found = violations(&changed(from, to));
        assert_eq!(found.len(), 1, "{from} -> {to}: {found:?}");
        assert!(found[0].contains(says), "{found:?}");
    }
    // Into a oneof, and out of one.
    let into = changed("  // A.\n  uint32 a = 1;\n", "")
        .replace("    // E.\n", "    // A.\n    uint32 a = 1;\n    // E.\n");
    let found = violations(&into);
    assert_eq!(found, ["field topsched.v1.M.a changed from `singular uint32 -` to `singular uint32 oneof pick`"]);
}

#[test]
fn removing_needs_the_number_and_the_name_reserved() {
    let removed = changed("  // A.\n  uint32 a = 1;\n", "");
    assert_eq!(
        violations(&removed),
        ["field topsched.v1.M.a was removed without reserving it: reserve number 1 and name \"a\""]
    );
    let by_number = changed("  // A.\n  uint32 a = 1;\n", "  reserved 1;\n");
    assert_eq!(violations(&by_number).len(), 1);
    let by_name = changed("  // A.\n  uint32 a = 1;\n", "  reserved \"a\";\n");
    assert_eq!(violations(&by_name).len(), 1);
    let by_both = changed(
        "  // A.\n  uint32 a = 1;\n",
        "  reserved 1;\n  reserved \"a\";\n",
    );
    assert_eq!(violations(&by_both), Vec::<String>::new());
    // A range that covers it will do.
    let by_range = changed(
        "  // A.\n  uint32 a = 1;\n",
        "  reserved 1 to 1;\n  reserved \"a\";\n",
    );
    assert_eq!(violations(&by_range), Vec::<String>::new());

    // Enum values alike; their ranges include their end.
    let value = changed("  // Two.\n  K_TWO = 2;\n", "");
    assert_eq!(
        violations(&value),
        ["enum value topsched.v1.K.K_TWO was removed without reserving it: reserve number 2 and \
          name \"K_TWO\""]
    );
    let value = changed(
        "  // Two.\n  K_TWO = 2;\n",
        "  reserved 2;\n  reserved \"K_TWO\";\n",
    );
    assert_eq!(violations(&value), Vec::<String>::new());
}

#[test]
fn reusing_a_removed_number_is_refused() {
    let reused = changed("  // A.\n  uint32 a = 1;\n", "  // Z.\n  uint64 z = 1;\n");
    let report = report(&reused);
    assert_eq!(
        report.violations,
        ["field topsched.v1.M.a was removed and its number 1 reused by z"]
    );
    // A rename is a removal and a reuse.
    let renamed = changed("uint32 a = 1;", "uint32 alpha = 1;");
    assert_eq!(
        violations(&renamed),
        ["field topsched.v1.M.a was removed and its number 1 reused by alpha"]
    );
    let value = changed("K_TWO = 2;", "K_DEUX = 2;");
    assert_eq!(
        violations(&value),
        ["enum value topsched.v1.K.K_TWO was removed and its number 2 reused by K_DEUX"]
    );
}

#[test]
fn deleting_or_moving_a_type_service_or_rpc_is_refused() {
    let deleted = changed("// K.\nenum K {", "// K.\nenum Kind {")
        .replace("K_UNSPECIFIED", "KIND_UNSPECIFIED")
        .replace("K_ONE", "KIND_ONE")
        .replace("K_TWO", "KIND_TWO");
    let found = violations(&deleted);
    assert_eq!(found, ["enum topsched.v1.K was deleted or renamed"]);

    let rpc = changed(
        "rpc Do(DoRequest) returns (DoResponse);",
        "rpc Do(DoRequest) returns (stream DoResponse);",
    );
    assert_eq!(
        violations(&rpc),
        ["RPC topsched.v1.DoService.Do changed from .topsched.v1.DoRequest .topsched.v1.DoResponse \
          unary to .topsched.v1.DoRequest .topsched.v1.DoResponse server-streaming"]
    );
    let gone = changed("  // Do.\n  rpc Do(DoRequest) returns (DoResponse);\n", "");
    assert_eq!(
        violations(&gone),
        ["RPC topsched.v1.DoService.Do was deleted or renamed"]
    );

    // The enum moves to a file of its own: FILE rules call that breaking,
    // since languages that generate per file see a type disappear.
    let without = BASE.split("// K.\n").next().unwrap().to_owned()
        + BASE
            .split_once("// The request of `Do`.")
            .map(|(_, rest)| rest)
            .map(|rest| format!("// The request of `Do`.{rest}"))
            .unwrap()
            .as_str();
    let enum_file = "// B.\nsyntax = \"proto3\";\n\npackage topsched.v1;\n\n// K.\nenum K {\n  // Zero.\n  K_UNSPECIFIED = 0;\n  // One.\n  K_ONE = 1;\n  // Two.\n  K_TWO = 2;\n}\n";
    let report = report_files(&[
        ("topsched/v1/a.proto", &without),
        ("topsched/v1/b.proto", enum_file),
    ]);
    assert_eq!(
        report.violations,
        ["enum topsched.v1.K moved from topsched/v1/a.proto to topsched/v1/b.proto"]
    );
    assert_eq!(report.new_lines, ["file\ttopsched/v1/b.proto"]);

    // A file that disappears takes everything with it.
    let other =
        "// B.\nsyntax = \"proto3\";\n\npackage topsched.v1;\n\n// Other.\nmessage Other {}\n";
    let report = report_files(&[("topsched/v1/b.proto", other)]);
    assert!(report
        .violations
        .contains(&"file topsched/v1/a.proto was deleted".to_owned()));
    assert!(report
        .violations
        .contains(&"message topsched.v1.M was deleted or renamed".to_owned()));
}

#[test]
fn an_empty_file_is_not_locked_until_it_declares_something() {
    let empty = "// E.\nsyntax = \"proto3\";\n\npackage topsched.v1;\n";
    let report = report_files(&[
        ("topsched/v1/a.proto", BASE),
        ("topsched/v1/empty.proto", empty),
    ]);
    assert_eq!(report, LockReport::default());
    let declares = format!("{empty}\n// N.\nmessage N {{}}\n");
    let report = report_files(&[
        ("topsched/v1/a.proto", BASE),
        ("topsched/v1/empty.proto", &declares),
    ]);
    assert_eq!(
        report.new_lines,
        [
            "file\ttopsched/v1/empty.proto",
            "message\t.topsched.v1.N\ttopsched/v1/empty.proto",
        ]
    );
}

#[test]
fn the_lock_sees_one_package_only() {
    let other = "// O.\nsyntax = \"proto3\";\n\npackage elsewhere.v1;\n\n// O.\nmessage O {\n  // X.\n  uint32 x = 1;\n}\n";
    let report = report_files(&[
        ("topsched/v1/a.proto", BASE),
        ("elsewhere/v1/o.proto", other),
    ]);
    assert_eq!(report, LockReport::default());
}
