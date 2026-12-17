//! The schema's discipline: the API follows every rule, and every rule
//! catches what it is there to catch.
//!
//! The rules live in `tests/schema/mod.rs`. The API must break none of
//! them. Each fixture below breaks one, or a few, and the linter must
//! report exactly those, no more: a rule that went quiet, or one that
//! cried wolf, fails here.

mod schema;

use std::collections::BTreeSet;
use std::path::Path;

use schema::{
    api, compile, is_lower_snake_case, is_pascal_case, is_upper_snake_case, lint, try_compile,
    upper_snake, PACKAGE,
};

fn crate_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// A file of the API's package, with its header.
fn api_file(body: &str) -> String {
    format!("// A fixture.\nsyntax = \"proto3\";\n\npackage topsched.v1;\n\n{body}")
}

/// The rules and elements the linter finds in a one-file fixture.
fn findings(body: &str) -> BTreeSet<(String, String)> {
    findings_in(&[("topsched/v1/fixture.proto", &api_file(body))])
}

fn findings_in(files: &[(&str, &str)]) -> BTreeSet<(String, String)> {
    lint(&compile(files), PACKAGE)
        .into_iter()
        .map(|finding| (finding.rule.to_owned(), finding.element))
        .collect()
}

fn expect(pairs: &[(&str, &str)]) -> BTreeSet<(String, String)> {
    pairs
        .iter()
        .map(|(rule, element)| ((*rule).to_owned(), (*element).to_owned()))
        .collect()
}

// ---------------------------------------------------------------------
// The API
// ---------------------------------------------------------------------

#[test]
fn the_api_breaks_no_rule() {
    let found = lint(&api(), PACKAGE);
    let listed: Vec<String> = found.iter().map(ToString::to_string).collect();
    assert!(
        listed.is_empty(),
        "the API breaks the schema's rules:\n{}",
        listed.join("\n")
    );
}

#[test]
fn the_descriptor_holds_every_file_of_the_api_and_nothing_else() {
    let dir = crate_dir().join("proto/topsched/v1");
    let mut on_disk: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".proto"))
        .map(|name| format!("topsched/v1/{name}"))
        .collect();
    on_disk.sort();
    let mut compiled: Vec<String> = api()
        .file
        .iter()
        .map(|file| file.name().to_owned())
        .collect();
    compiled.sort();
    assert_eq!(compiled, on_disk);
    assert!(compiled.contains(&"topsched/v1/common.proto".to_owned()));
    // Comments came along: the descriptor is also what reflection serves.
    let common = api()
        .file
        .into_iter()
        .find(|file| file.name() == "topsched/v1/common.proto")
        .unwrap();
    assert!(common
        .source_code_info
        .is_some_and(|info| !info.location.is_empty()));
    assert_eq!(topsched_proto::PACKAGE, PACKAGE);
}

#[test]
fn no_file_of_the_api_has_an_option_line() {
    for file in api().file {
        let text = std::fs::read_to_string(crate_dir().join("proto").join(file.name())).unwrap();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_start();
            assert!(
                !line.starts_with("option ") && !line.contains("[("),
                "{}:{}: `{line}`: options are set only where the code generator needs them, and \
                 prost needs none",
                file.name(),
                number + 1
            );
        }
    }
}

#[test]
fn buf_is_configured_with_the_standard_lint_rules_and_file_breaking_rules() {
    let text = std::fs::read_to_string(crate_dir().join("proto/buf.yaml")).unwrap();
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .collect();
    assert_eq!(
        lines,
        [
            "version: v2",
            "lint:",
            "  use:",
            "    - STANDARD",
            "breaking:",
            "  use:",
            "    - FILE",
        ],
        "proto/buf.yaml"
    );
    for exception in ["except", "ignore", "allow_comment_ignores", "disallow"] {
        assert!(
            !text.contains(exception),
            "buf.yaml has an exception: {exception}"
        );
    }
}

// ---------------------------------------------------------------------
// The rules, one at a time
// ---------------------------------------------------------------------

#[test]
fn a_file_that_follows_every_rule_is_found_clean() {
    let body = r#"
// A thing with all the trimmings.
message Thing {
  // When it was made.
  uint64 created_ms = 1;
  // How long it may take.
  uint64 timeout_ms = 2;
  // Its bandwidth.
  uint64 link_mbps = 3;
  // Its memory.
  uint64 memory_mib = 4;
  // Its share.
  uint32 share_bp = 5;
  // Its name ID.
  string workload_id = 6;
  // Its numeric IDs.
  repeated uint32 gpu_ids = 7;
  // The store's revision.
  uint64 revision = 8;
  // The leader's epoch.
  uint64 leader_epoch = 9;
  // Present or not.
  optional uint32 count = 10;
  // Labels, as a sorted list.
  repeated Entry labels = 11;
  // One of two.
  oneof pick {
    // A number.
    uint32 number = 12;
    // A name.
    string name = 13;
  }
  // A nested message.
  message Entry {
    // The key.
    string key = 1;
    // The value.
    string value = 2;
  }
  // A nested enum.
  enum Kind {
    // Not set.
    KIND_UNSPECIFIED = 0;
    // One kind.
    KIND_ONE = 1;
  }
  // Its kind.
  Kind kind = 14;
  // Its colour.
  HTTPColor color = 16;
  // A removed field, reserved by number and by name.
  reserved 15;
  reserved "old";
}

// Colours, with an acronym in the name.
enum HTTPColor {
  // Not set.
  HTTP_COLOR_UNSPECIFIED = 0;
  // Red.
  HTTP_COLOR_RED = 1;
}

// The request of `Make`.
message MakeRequest {
  // What to make.
  Thing thing = 1;
}

// The response of `Make`.
message MakeResponse {
  // What was made.
  Thing thing = 1;
}

// A service that follows the rules.
service ThingService {
  // Makes a thing.
  rpc Make(MakeRequest) returns (MakeResponse);
}
"#;
    assert_eq!(findings(body), expect(&[]));
}

#[test]
fn no_float_and_no_double() {
    let body = r#"
// M.
message M {
  // A score.
  double score = 1;
  // A weight.
  float weight = 2;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("NO_FLOAT", "topsched.v1.M.score"),
            ("NO_FLOAT", "topsched.v1.M.weight")
        ])
    );
}

#[test]
fn no_maps() {
    let body = r#"
// M.
message M {
  // Labels.
  map<string, string> labels = 1;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[("NO_MAP", "topsched.v1.M.labels")])
    );
}

#[test]
fn no_well_known_timestamps_or_durations() {
    let body = r#"
import "google/protobuf/timestamp.proto";
import "google/protobuf/duration.proto";

// M.
message M {
  // When.
  google.protobuf.Timestamp created = 1;
  // How long.
  google.protobuf.Duration timeout = 2;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("NO_WELL_KNOWN_TYPES", "topsched/v1/fixture.proto"),
            ("NO_WELL_KNOWN_TYPES", "topsched.v1.M.created"),
            ("NO_WELL_KNOWN_TYPES", "topsched.v1.M.timeout"),
        ])
    );
}

#[test]
fn a_unit_suffix_fixes_the_type() {
    let body = r#"
// M.
message M {
  // Signed milliseconds.
  int64 deadline_ms = 1;
  // Narrow milliseconds.
  uint32 runtime_ms = 2;
  // Narrow bandwidth.
  uint32 link_mbps = 3;
  // Narrow memory.
  uint32 memory_mib = 4;
  // Wide basis points.
  uint64 share_bp = 5;
  // A narrow revision.
  uint32 revision = 6;
  // A signed epoch.
  int64 leader_epoch = 7;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("UNIT_TYPE", "topsched.v1.M.deadline_ms"),
            ("UNIT_TYPE", "topsched.v1.M.runtime_ms"),
            ("UNIT_TYPE", "topsched.v1.M.link_mbps"),
            ("UNIT_TYPE", "topsched.v1.M.memory_mib"),
            ("UNIT_TYPE", "topsched.v1.M.share_bp"),
            ("UNIT_TYPE", "topsched.v1.M.revision"),
            ("UNIT_TYPE", "topsched.v1.M.leader_epoch"),
        ])
    );
}

#[test]
fn a_quantity_names_the_cores_unit() {
    let body = r#"
// M.
message M {
  // No unit.
  uint64 created_at = 1;
  // No unit.
  uint64 timeout = 2;
  // Another unit.
  uint32 memory_gb = 3;
  // Another unit.
  uint64 ttl_seconds = 4;
  // No unit.
  uint64 duration = 5;
  // Another unit.
  uint64 link_gbps = 6;
  // No unit.
  uint32 utilization_percent = 7;
  // Not a number: free to say what it likes.
  string display_time = 8;
  // A count has no unit.
  uint32 count = 9;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("UNIT_SUFFIX", "topsched.v1.M.created_at"),
            ("UNIT_SUFFIX", "topsched.v1.M.timeout"),
            ("UNIT_SUFFIX", "topsched.v1.M.memory_gb"),
            ("UNIT_SUFFIX", "topsched.v1.M.ttl_seconds"),
            ("UNIT_SUFFIX", "topsched.v1.M.duration"),
            ("UNIT_SUFFIX", "topsched.v1.M.link_gbps"),
            ("UNIT_SUFFIX", "topsched.v1.M.utilization_percent"),
        ])
    );
}

#[test]
fn ids_are_strings_or_uint32() {
    let body = r#"
// M.
message M {
  // A wide numeric ID.
  uint64 gpu_id = 1;
  // Signed numeric IDs.
  repeated int32 domain_ids = 2;
  // A name ID.
  string workload_id = 3;
  // A numeric ID.
  uint32 node_id = 4;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("ID_TYPE", "topsched.v1.M.domain_ids"),
            ("ID_TYPE", "topsched.v1.M.gpu_id")
        ])
    );
}

#[test]
fn messages_fields_and_oneofs_are_cased() {
    let body = r#"
// M.
message bad_name {
  // F.
  uint32 BadField = 1;
  // O.
  oneof Pick {
    // A.
    uint32 a = 2;
  }
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("MESSAGE_PASCAL_CASE", "topsched.v1.bad_name"),
            ("FIELD_LOWER_SNAKE_CASE", "topsched.v1.bad_name.BadField"),
            ("ONEOF_LOWER_SNAKE_CASE", "topsched.v1.bad_name.Pick"),
        ])
    );
}

#[test]
fn enum_values_carry_the_prefix_and_start_unspecified() {
    let body = r#"
// Colours.
enum Color {
  // Zero.
  RED = 0;
  // One.
  GREEN = 1;
  // Two.
  COLOR_blue = 2;
  // Three: only the prefix.
  COLOR_ = 3;
}

// Shades.
enum shade {
  // Zero.
  SHADE_UNSPECIFIED = 0;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("ENUM_ZERO_VALUE_SUFFIX", "topsched.v1.Color"),
            ("ENUM_VALUE_PREFIX", "topsched.v1.Color.RED"),
            ("ENUM_VALUE_PREFIX", "topsched.v1.Color.GREEN"),
            (
                "ENUM_VALUE_UPPER_SNAKE_CASE",
                "topsched.v1.Color.COLOR_blue"
            ),
            ("ENUM_VALUE_UPPER_SNAKE_CASE", "topsched.v1.Color.COLOR_"),
            ("ENUM_VALUE_PREFIX", "topsched.v1.Color.COLOR_"),
            ("ENUM_PASCAL_CASE", "topsched.v1.shade"),
        ])
    );
}

#[test]
fn enums_do_not_alias() {
    let body = r#"
// Colours.
enum Color {
  option allow_alias = true;
  // Zero.
  COLOR_UNSPECIFIED = 0;
  // Red.
  COLOR_RED = 1;
  // Red again.
  COLOR_ROUGE = 1;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("ENUM_NO_ALLOW_ALIAS", "topsched.v1.Color"),
            ("ENUM_NO_ALLOW_ALIAS", "topsched.v1.Color.COLOR_ROUGE"),
        ])
    );
}

#[test]
fn every_rpc_has_a_request_and_a_response_of_its_own() {
    let body = r#"
// A thing.
message Thing {
  // A name.
  string name = 1;
}

// The request of `Get`.
message GetRequest {
  // A name.
  string name = 1;
}

// The response of `Get`.
message GetResponse {
  // The thing.
  Thing thing = 1;
}

// No suffix.
service Things {
  // Takes and returns one message.
  rpc Echo(Thing) returns (Thing);
  // Not PascalCase.
  rpc get_thing(GetRequest) returns (GetResponse);
  // Shares another RPC's messages.
  rpc Get(GetRequest) returns (GetResponse);
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("SERVICE_SUFFIX", "topsched.v1.Things"),
            ("RPC_REQUEST_STANDARD_NAME", "topsched.v1.Things.Echo"),
            ("RPC_RESPONSE_STANDARD_NAME", "topsched.v1.Things.Echo"),
            ("RPC_PASCAL_CASE", "topsched.v1.Things.get_thing"),
            ("RPC_REQUEST_STANDARD_NAME", "topsched.v1.Things.get_thing"),
            ("RPC_RESPONSE_STANDARD_NAME", "topsched.v1.Things.get_thing"),
            ("RPC_REQUEST_RESPONSE_UNIQUE", "topsched.v1.Thing"),
            ("RPC_REQUEST_RESPONSE_UNIQUE", "topsched.v1.GetRequest"),
            ("RPC_REQUEST_RESPONSE_UNIQUE", "topsched.v1.GetResponse"),
        ])
    );
}

#[test]
fn every_element_has_a_leading_comment() {
    let body = r#"
message Bare {
  uint32 count = 1;
  oneof pick {
    uint32 a = 2;
  }
  // A trailing comment is not a leading one.
  message Nested {}
}

enum Kind {
  KIND_UNSPECIFIED = 0;
}

// The request of `Do`.
message DoRequest {}

// The response of `Do`.
message DoResponse {}

service DoService {
  rpc Do(DoRequest) returns (DoResponse);
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("COMMENTS", "topsched.v1.Bare"),
            ("COMMENTS", "topsched.v1.Bare.count"),
            ("COMMENTS", "topsched.v1.Bare.pick"),
            ("COMMENTS", "topsched.v1.Bare.a"),
            ("COMMENTS", "topsched.v1.Kind"),
            ("COMMENTS", "topsched.v1.Kind.KIND_UNSPECIFIED"),
            ("COMMENTS", "topsched.v1.DoService"),
            ("COMMENTS", "topsched.v1.DoService.Do"),
        ])
    );
}

#[test]
fn options_only_where_the_generator_needs_them() {
    let body = r#"
option java_package = "dev.topsched.v1";

// M.
message M {
  option deprecated = true;
  // F.
  uint32 count = 1 [deprecated = true];
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("NO_OPTIONS", "topsched/v1/fixture.proto"),
            ("NO_OPTIONS", "topsched.v1.M"),
            ("NO_OPTIONS", "topsched.v1.M.count"),
        ])
    );
}

#[test]
fn optional_is_for_scalars() {
    let body = r#"
// M.
message M {
  // Has presence already.
  optional N inner = 1;
  // Fine.
  optional uint32 count = 2;
}

// N.
message N {}
"#;
    match try_compile(&[("topsched/v1/fixture.proto", &api_file(body))]) {
        Ok(_) => assert_eq!(
            findings(body),
            expect(&[("OPTIONAL_SCALAR", "topsched.v1.M.inner")])
        ),
        // A compiler that refuses it does the rule's work.
        Err(error) => assert!(error.contains("optional"), "{error}"),
    }
}

#[test]
fn a_removed_field_is_reserved_by_number_and_by_name() {
    let by_number = r#"
// M.
message M {
  // F.
  uint32 count = 1;
  reserved 2, 3;
  reserved "old";
}
"#;
    assert_eq!(
        findings(by_number),
        expect(&[("RESERVED_BY_NAME", "topsched.v1.M")])
    );
    let by_both = r#"
// M.
message M {
  // F.
  uint32 count = 1;
  reserved 2, 3;
  reserved "old", "older";
}
"#;
    assert_eq!(findings(by_both), expect(&[]));
}

#[test]
fn files_are_proto3_in_the_packages_directory_with_snake_case_names() {
    let header = |syntax: &str, package: &str| {
        format!("// F.\nsyntax = \"{syntax}\";\n\npackage {package};\n\n// M.\nmessage M{{}}\n")
    };
    assert_eq!(
        findings_in(&[("topsched/v1/old.proto", &header("proto2", "topsched.v1"))]),
        expect(&[("SYNTAX_PROTO3", "topsched/v1/old.proto")])
    );
    assert_eq!(
        findings_in(&[("topsched/v1/other.proto", &header("proto3", "topsched.v2"))]),
        expect(&[("PACKAGE", "topsched/v1/other.proto")])
    );
    assert_eq!(
        findings_in(&[(
            "elsewhere/misplaced.proto",
            &header("proto3", "topsched.v1")
        )]),
        expect(&[("PACKAGE_DIRECTORY_MATCH", "elsewhere/misplaced.proto")])
    );
    assert_eq!(
        findings_in(&[(
            "topsched/v1/deeper/nested.proto",
            &header("proto3", "topsched.v1")
        )]),
        expect(&[("PACKAGE_DIRECTORY_MATCH", "topsched/v1/deeper/nested.proto")])
    );
    assert_eq!(
        findings_in(&[(
            "topsched/v1/BadName.proto",
            &header("proto3", "topsched.v1")
        )]),
        expect(&[("FILE_LOWER_SNAKE_CASE", "topsched/v1/BadName.proto")])
    );
}

#[test]
fn imports_are_neither_public_nor_weak() {
    let other = api_file("// O.\nmessage Other {}\n");
    let main = api_file(
        "import public \"topsched/v1/other.proto\";\n\n// M.\nmessage M {\n  // O.\n  Other other = 1;\n}\n",
    );
    assert_eq!(
        findings_in(&[
            ("topsched/v1/other.proto", &other),
            ("topsched/v1/main.proto", &main)
        ]),
        expect(&[("IMPORT_NO_PUBLIC", "topsched/v1/main.proto")])
    );
}

#[test]
fn an_import_must_be_used() {
    let other = api_file(
        "// O.\nmessage Other {}\n\n// E.\nenum Mode {\n  // Unset.\n  MODE_UNSPECIFIED = 0;\n}\n",
    );
    let import = "import \"topsched/v1/other.proto\";\n\n";
    let lint_main = |body: &str| {
        let main = api_file(&format!("{import}{body}"));
        findings_in(&[
            ("topsched/v1/other.proto", &other),
            ("topsched/v1/main.proto", &main),
        ])
    };
    // Nothing of the import is named.
    assert_eq!(
        lint_main("// M.\nmessage M {\n  // A.\n  uint32 a = 1;\n}\n"),
        expect(&[("IMPORT_USED", "topsched/v1/main.proto")])
    );
    // A field uses it; so does a field of a nested message; so does an
    // enum of it.
    assert_eq!(
        lint_main("// M.\nmessage M {\n  // O.\n  Other other = 1;\n}\n"),
        expect(&[])
    );
    assert_eq!(
        lint_main(
            "// M.\nmessage M {\n  // N.\n  message N {\n    // O.\n    repeated Other others = 1;\n  }\n  // N.\n  N n = 1;\n}\n"
        ),
        expect(&[])
    );
    assert_eq!(
        lint_main("// M.\nmessage M {\n  // E.\n  Mode mode = 1;\n}\n"),
        expect(&[])
    );
    // An RPC that takes or returns a type of the import uses it too; the
    // RPC's own rules have their say about that.
    assert_eq!(
        lint_main(
            "// The request.\nmessage GetRequest {}\n\n// S.\nservice FixtureService {\n  // Get.\n  rpc Get(GetRequest) returns (Other);\n}\n"
        ),
        expect(&[(
            "RPC_RESPONSE_STANDARD_NAME",
            "topsched.v1.FixtureService.Get"
        )])
    );
}

#[test]
fn a_unit_alone_is_a_unit_too() {
    // `mbps` is megabits a second whether or not anything comes before it.
    let body = r#"
// M.
message M {
  // Narrow bandwidth.
  uint32 mbps = 1;
  // Signed milliseconds.
  int64 ms = 2;
  // Narrow memory.
  uint32 mib = 3;
  // Wide basis points.
  uint64 bp = 4;
}

// Fine.
message Fine {
  // Bandwidth.
  uint64 mbps = 1;
  // Milliseconds.
  uint64 ms = 2;
  // Memory.
  uint64 mib = 3;
  // Basis points.
  uint32 bp = 4;
}
"#;
    assert_eq!(
        findings(body),
        expect(&[
            ("UNIT_TYPE", "topsched.v1.M.mbps"),
            ("UNIT_TYPE", "topsched.v1.M.ms"),
            ("UNIT_TYPE", "topsched.v1.M.mib"),
            ("UNIT_TYPE", "topsched.v1.M.bp"),
        ])
    );
}

#[test]
fn the_one_wide_ratio_is_wide_and_no_other_is() {
    // The listed field must be uint64; a field of the same name anywhere
    // else is held to the rule.
    let fixture = |listed: &str, other: &str| {
        format!(
            "// The listed one.\nmessage GetQueueStatusResponse {{\n  // Standing.\n  {listed} standing_bp = 1;\n}}\n\n// Another.\nmessage Other {{\n  // Standing.\n  {other} standing_bp = 1;\n}}\n"
        )
    };
    assert_eq!(findings(&fixture("uint64", "uint32")), expect(&[]));
    assert_eq!(
        findings(&fixture("uint32", "uint32")),
        expect(&[(
            "UNIT_TYPE",
            "topsched.v1.GetQueueStatusResponse.standing_bp"
        )])
    );
    assert_eq!(
        findings(&fixture("uint64", "uint64")),
        expect(&[("UNIT_TYPE", "topsched.v1.Other.standing_bp")])
    );
    // And the message says which width, and why.
    let found = lint(
        &compile(&[(
            "topsched/v1/fixture.proto",
            &api_file(&fixture("uint32", "uint32")),
        )]),
        PACKAGE,
    );
    assert_eq!(
        found.iter().map(ToString::to_string).collect::<Vec<_>>(),
        vec![
            "UNIT_TYPE topsched.v1.GetQueueStatusResponse.standing_bp: a field in basis points \
             that are not capped (listed in WIDE_BASIS_POINTS) is uint64, not uint32"
                .to_owned()
        ]
    );
}

// ---------------------------------------------------------------------
// The names the rules use
// ---------------------------------------------------------------------

#[test]
fn case_checks_agree_with_buf() {
    for name in ["Reason", "ReasonTrail", "HTTPColor", "V1"] {
        assert!(is_pascal_case(name), "{name}");
    }
    for name in ["reason", "Reason_Trail", "reason_trail", "_X", ""] {
        assert!(!is_pascal_case(name), "{name}");
    }
    for name in ["count", "domain_id", "page_size", "tp2", "v1_name"] {
        assert!(is_lower_snake_case(name), "{name}");
    }
    for name in ["Count", "domainId", "page__size", "_x", "x_", "", "1x"] {
        assert!(!is_lower_snake_case(name), "{name}");
    }
    for name in ["REASON_CODE_UNSPECIFIED", "A", "GPU_2"] {
        assert!(is_upper_snake_case(name), "{name}");
    }
    for name in ["Reason_CODE", "REASON__CODE", "REASON_", "_REASON", ""] {
        assert!(!is_upper_snake_case(name), "{name}");
    }
    for (name, prefix) in [
        ("ReasonCode", "REASON_CODE"),
        ("TopologyLevel", "TOPOLOGY_LEVEL"),
        ("ErrorCode", "ERROR_CODE"),
        ("HTTPColor", "HTTP_COLOR"),
        ("GpuV2Model", "GPU_V2_MODEL"),
        ("Kind", "KIND"),
    ] {
        assert_eq!(upper_snake(name), prefix);
    }
}
