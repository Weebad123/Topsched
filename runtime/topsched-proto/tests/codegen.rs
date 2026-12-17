//! The code-generation pipeline: it needs no `protoc`, makes a client and
//! a server of every service, writes the descriptor set, and derives `Eq`
//! and `Hash` exactly where every field allows it, once.
//!
//! The pipeline is `build_support/codegen.rs`, the very file `build.rs`
//! runs, included here; and what the build itself wrote is read from
//! `OUT_DIR`.

#[path = "../build_support/codegen.rs"]
mod codegen;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use prost::Message;
use prost_types::FileDescriptorSet;

fn crate_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn names(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn selftest() -> FileDescriptorSet {
    let root = crate_dir().join("fixtures/selftest");
    let files = codegen::proto_files(&root).unwrap();
    codegen::compile(&root, &files).unwrap()
}

/// How many times `Eq` is derived for the struct or enum `name` in the
/// generated `code`. `None` if there is no such type. Attributes may run
/// over several lines, as the generator formats long derive lists.
fn eq_derives(code: &str, name: &str) -> Option<usize> {
    let declarations = [
        format!("pub struct {name} {{"),
        format!("pub enum {name} {{"),
    ];
    let mut attributes: Vec<String> = Vec::new();
    let mut open = 0i32;
    for line in code.lines().map(str::trim) {
        if open > 0 || line.starts_with("#[") {
            if open == 0 {
                attributes.push(String::new());
            }
            let current = attributes.last_mut().expect("an attribute was started");
            current.push_str(line);
            open += line.matches('[').count() as i32 - line.matches(']').count() as i32;
        } else if line.starts_with("///") {
            // Documentation before the attributes.
        } else if declarations.iter().any(|declaration| line == declaration) {
            let count = attributes
                .iter()
                .filter_map(|attribute| {
                    attribute
                        .strip_prefix("#[derive(")
                        .and_then(|rest| rest.strip_suffix(")]"))
                })
                .flat_map(|items| items.split(','))
                .filter(|item| item.trim() == "Eq")
                .count();
            return Some(count);
        } else {
            attributes.clear();
        }
    }
    None
}

// ---------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------

/// Every message of `fds`, nested ones included, by fully qualified name.
fn all_messages(fds: &FileDescriptorSet) -> BTreeSet<String> {
    fn walk(scope: &str, messages: &[prost_types::DescriptorProto], into: &mut BTreeSet<String>) {
        for message in messages {
            let name = format!("{scope}.{}", message.name());
            walk(&name, &message.nested_type, into);
            into.insert(name);
        }
    }
    let mut all = BTreeSet::new();
    for file in &fds.file {
        walk(
            &format!(".{}", file.package()),
            &file.message_type,
            &mut all,
        );
    }
    all
}

#[test]
fn every_api_message_derives_eq_and_hash_by_exactly_one_route() {
    let fds = FileDescriptorSet::decode(topsched_proto::FILE_DESCRIPTOR_SET).unwrap();
    let plan = codegen::eq_hash_plan(&fds);
    let all = all_messages(&fds);
    // The schema has no float and no map, so everything derives.
    assert_eq!(plan.derivable, all);
    assert!(plan.refused.is_empty(), "{:?}", plan.refused);

    // Each message derives through prost, through its own attribute, or
    // through the attribute of a message around it: one route, never two.
    assert!(plan.by_prost.is_disjoint(&plan.message_attributes));
    for name in &all {
        let mut routes = usize::from(plan.by_prost.contains(name));
        let mut scope = name.as_str();
        while let Some((outer, _)) = scope.rsplit_once('.') {
            routes += usize::from(plan.message_attributes.contains(scope));
            scope = outer;
        }
        assert_eq!(routes, 1, "{name} derives by {routes} routes");
    }

    // Spot checks, by prost's rule: a repeated message field, or a message
    // that holds one, needs the attribute; scalars, repeated scalars and
    // single derivable messages do not.
    for by_prost in [
        ".topsched.v1.Reason",
        ".topsched.v1.Label",
        ".topsched.v1.GpuModel",
        ".topsched.v1.Node",
        ".topsched.v1.Link",
        ".topsched.v1.HealthRecord",
        ".topsched.v1.GeneratorSpec",
        ".topsched.v1.GpuSlice",
        ".topsched.v1.GpuSlice.Whole",
        ".topsched.v1.ParallelismShape",
    ] {
        assert!(plan.by_prost.contains(by_prost), "{by_prost}");
    }
    for attributed in [
        ".topsched.v1.ReasonTrail",
        ".topsched.v1.ErrorDetail",
        ".topsched.v1.ExplicitTopology",
        ".topsched.v1.TopologySpec",
        ".topsched.v1.CommProfile",
        ".topsched.v1.Constraints",
        ".topsched.v1.Workload",
        ".topsched.v1.WorkloadView",
        ".topsched.v1.Queue",
        ".topsched.v1.TopologySummary",
        // Holds a CommProfile, which holds a list of entries.
        ".topsched.v1.RoleSet",
    ] {
        assert!(plan.message_attributes.contains(attributed), "{attributed}");
    }
    // A oneof gets the attribute exactly when a member needs it.
    assert_eq!(
        plan.oneof_attributes,
        names(&[
            ".topsched.v1.GpuSelector.kind",
            ".topsched.v1.TopologySpec.kind"
        ])
    );
}

#[test]
fn the_plan_derives_where_every_field_allows_and_nowhere_else() {
    let plan = codegen::eq_hash_plan(&selftest());
    let p = ".topsched.selftest.v1.";
    let full = |items: &[&str]| -> BTreeSet<String> {
        items.iter().map(|item| format!("{p}{item}")).collect()
    };
    assert_eq!(
        plan.derivable,
        full(&[
            "Bag",
            "BagChoice",
            "Basket",
            "Basket.Group",
            "Chain",
            "Choice",
            "EchoRequest",
            "EchoResponse",
            "Mixed",
            "Mixed.Good",
            "Outer",
            "Outer.Inner",
            "Outer.Inner.Deepest",
            "Ping",
            "Plain",
            "Pong",
            "Tree.Leaf",
            "WatchRequest",
            "WatchResponse",
        ])
    );
    assert_eq!(
        plan.by_prost,
        full(&[
            "Choice",
            "EchoRequest",
            "EchoResponse",
            "Mixed",
            "Mixed.Good",
            "Outer",
            "Outer.Inner",
            "Outer.Inner.Deepest",
            "Plain",
            "Tree.Leaf",
            "WatchRequest",
            "WatchResponse",
        ])
    );
    // `Basket.Group` gets it from `Basket`.
    assert_eq!(
        plan.message_attributes,
        full(&["Bag", "BagChoice", "Basket", "Chain", "Ping", "Pong"])
    );
    assert_eq!(
        plan.derivable_oneofs,
        full(&["BagChoice.bag_pick", "Choice.pick"])
    );
    assert_eq!(plan.oneof_attributes, full(&["BagChoice.bag_pick"]));

    let refused: Vec<(&str, &str)> = plan
        .refused
        .iter()
        .map(|(name, why)| (&name[p.len()..], why.as_str()))
        .collect();
    assert_eq!(
        refused,
        [
            ("BadChoice", "field floating holds .topsched.selftest.v1.Floating, which does not derive"),
            ("Floating", "field ratio is a floating-point number"),
            ("HoldsFloating", "field inner holds .topsched.selftest.v1.Floating, which does not derive"),
            ("Mapped", "field entries is a map"),
            ("Mapped.EntriesEntry", "a map entry has no struct"),
            ("Mixed.Bad", "field ratio is a floating-point number"),
            (
                "Tree",
                "nested message .topsched.selftest.v1.Tree.Leaf derives through prost already, and \
                 the attribute this message needs would derive it twice"
            ),
        ]
    );
}

// ---------------------------------------------------------------------
// Generating
// ---------------------------------------------------------------------

/// Makes `protoc` unreachable for as long as it lives: `PROTOC` points
/// at nothing and `PATH` at an empty directory.
struct NoProtoc {
    protoc: Option<std::ffi::OsString>,
    path: Option<std::ffi::OsString>,
    _empty: tempfile::TempDir,
}

impl NoProtoc {
    fn new() -> Self {
        let empty = tempfile::tempdir().unwrap();
        let guard = Self {
            protoc: std::env::var_os("PROTOC"),
            path: std::env::var_os("PATH"),
            _empty: empty,
        };
        std::env::set_var("PROTOC", guard._empty.path().join("protoc"));
        std::env::set_var("PATH", guard._empty.path());
        guard
    }
}

impl Drop for NoProtoc {
    fn drop(&mut self) {
        match self.protoc.take() {
            Some(value) => std::env::set_var("PROTOC", value),
            None => std::env::remove_var("PROTOC"),
        }
        match self.path.take() {
            Some(value) => std::env::set_var("PATH", value),
            None => std::env::remove_var("PATH"),
        }
    }
}

#[test]
fn the_pipeline_needs_no_protoc_and_makes_a_client_and_a_server_of_every_service() {
    let out = tempfile::tempdir().unwrap();
    let generated = {
        let _no_protoc = NoProtoc::new();
        codegen::generate(selftest(), out.path(), Some("selftest.bin"), true).unwrap()
    };
    assert_eq!(
        generated.rust_files,
        [out.path().join("topsched.selftest.v1.rs")]
    );
    let code = std::fs::read_to_string(&generated.rust_files[0]).unwrap();
    assert!(code.contains("pub mod selftest_service_client {"));
    assert!(code.contains("pub mod selftest_service_server {"));
    assert!(code.contains("pub async fn echo("));
    assert!(code.contains("pub async fn watch("));
    assert!(
        code.contains("type WatchStream"),
        "the streaming RPC has its stream type"
    );
    assert!(
        code.contains("pub async fn connect<D>("),
        "transport asked for"
    );
    assert!(code.contains("tonic_prost::ProstCodec"));

    // The descriptor set is written whole, and reads back as compiled.
    let descriptor = generated.descriptor.unwrap();
    assert_eq!(descriptor, out.path().join("selftest.bin"));
    let bytes = std::fs::read(&descriptor).unwrap();
    assert_eq!(
        FileDescriptorSet::decode(bytes.as_slice()).unwrap(),
        selftest()
    );

    // Without transport, no constructor that opens a connection.
    let bare = tempfile::tempdir().unwrap();
    let generated = codegen::generate(selftest(), bare.path(), None, false).unwrap();
    assert!(generated.descriptor.is_none());
    let code = std::fs::read_to_string(&generated.rust_files[0]).unwrap();
    assert!(code.contains("pub mod selftest_service_client {"));
    assert!(!code.contains("pub async fn connect<D>("));
    assert!(!code.contains("tonic::transport"));
}

#[test]
fn every_type_derives_eq_as_planned_and_never_twice() {
    let out = tempfile::tempdir().unwrap();
    let fds = selftest();
    let generated = codegen::generate(fds, out.path(), None, true).unwrap();
    let code = std::fs::read_to_string(&generated.rust_files[0]).unwrap();
    let plan = generated.plan;
    let mut checked = 0;
    for name in plan.derivable.iter().chain(plan.refused.keys()) {
        if name.ends_with("Entry") {
            continue; // A map entry has no struct.
        }
        let short = name.rsplit('.').next().unwrap();
        let expected = usize::from(plan.derivable.contains(name));
        assert_eq!(eq_derives(&code, short), Some(expected), "{name}");
        checked += 1;
    }
    assert_eq!(checked, 25);
    for (oneof, expected) in [("Pick", 1), ("BagPick", 1), ("BadPick", 0)] {
        assert_eq!(eq_derives(&code, oneof), Some(expected), "oneof {oneof}");
    }
    // A nested proto enum derives by itself, once, whatever its message.
    assert_eq!(eq_derives(&code, "Kind"), Some(1));
}

#[test]
fn proto_files_are_found_at_any_depth_in_order_and_bad_ones_named() {
    let dir = tempfile::tempdir().unwrap();
    assert!(codegen::proto_files(dir.path())
        .unwrap_err()
        .to_string()
        .contains("holds no .proto file"));
    for path in ["b.proto", "a.proto", "deep/c.proto", "notes.txt"] {
        let path = dir.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "syntax = \"proto3\";\npackage x.v1;\n").unwrap();
    }
    let found: Vec<PathBuf> = codegen::proto_files(dir.path())
        .unwrap()
        .into_iter()
        .map(|path| path.strip_prefix(dir.path()).unwrap().to_owned())
        .collect();
    assert_eq!(
        found,
        [
            PathBuf::from("a.proto"),
            PathBuf::from("b.proto"),
            PathBuf::from("deep/c.proto")
        ]
    );
    assert!(codegen::proto_files(&dir.path().join("missing")).is_err());

    std::fs::write(
        dir.path().join("a.proto"),
        "syntax = \"proto3\";\nmessage {\n",
    )
    .unwrap();
    let files = codegen::proto_files(dir.path()).unwrap();
    let error = codegen::compile(dir.path(), &files)
        .unwrap_err()
        .to_string();
    assert!(error.contains("a.proto"), "{error}");
}

// ---------------------------------------------------------------------
// What the build wrote
// ---------------------------------------------------------------------

#[test]
fn the_build_wrote_the_descriptor_where_the_crate_reads_it() {
    let out = Path::new(env!("OUT_DIR"));
    let written = std::fs::read(out.join(codegen::DESCRIPTOR_FILE)).unwrap();
    assert_eq!(codegen::DESCRIPTOR_FILE, "topsched_v1_descriptor.bin");
    assert_eq!(written, topsched_proto::FILE_DESCRIPTOR_SET);
    // Compiled afresh, the API gives the same descriptor: the build is
    // reproducible, and the crate is not stale.
    let root = crate_dir().join("proto");
    let files = codegen::proto_files(&root.join("topsched/v1")).unwrap();
    let fresh = codegen::compile(&root, &files).unwrap();
    assert_eq!(fresh.encode_to_vec(), written);
}

/// Every struct and enum the generated `code` declares, at any depth of
/// nesting, with how many times it derives `Eq`.
fn every_eq_derive(code: &str) -> Vec<(String, usize)> {
    let mut found = Vec::new();
    let mut attributes: Vec<String> = Vec::new();
    let mut open = 0i32;
    for line in code.lines().map(str::trim) {
        if open > 0 || line.starts_with("#[") {
            if open == 0 {
                attributes.push(String::new());
            }
            attributes
                .last_mut()
                .expect("an attribute was started")
                .push_str(line);
            open += line.matches('[').count() as i32 - line.matches(']').count() as i32;
            continue;
        }
        if line.starts_with("///") {
            continue;
        }
        let declared = ["pub struct ", "pub enum "]
            .iter()
            .find_map(|keyword| line.strip_prefix(keyword))
            .and_then(|rest| rest.strip_suffix(" {").or_else(|| rest.strip_suffix(" {}")));
        if let Some(name) = declared {
            let count = attributes
                .iter()
                .filter_map(|a| {
                    a.strip_prefix("#[derive(")
                        .and_then(|r| r.strip_suffix(")]"))
                })
                .flat_map(|items| items.split(','))
                .filter(|item| item.trim() == "Eq")
                .count();
            found.push((name.to_owned(), count));
        }
        attributes.clear();
    }
    found
}

#[test]
fn the_build_derives_eq_exactly_once_on_every_generated_type() {
    let code = std::fs::read_to_string(Path::new(env!("OUT_DIR")).join("topsched.v1.rs")).unwrap();
    let found = every_eq_derive(&code);
    let fds = FileDescriptorSet::decode(topsched_proto::FILE_DESCRIPTOR_SET).unwrap();
    // One struct per message, and more for enums and oneofs.
    assert!(
        found.len() > all_messages(&fds).len(),
        "{} types",
        found.len()
    );
    // A service's client and server are generic handles, not messages:
    // they derive neither. Everything else derives exactly once.
    let (services, messages): (Vec<_>, Vec<_>) =
        found.iter().partition(|(name, _)| name.ends_with("<T>"));
    let handles: Vec<&str> = services.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        handles,
        [
            "AdminServiceClient<T>",
            "AdminServiceServer<T>",
            "SchedulerServiceClient<T>",
            "SchedulerServiceServer<T>",
        ]
    );
    assert!(services.iter().all(|(_, count)| *count == 0));
    let wrong: Vec<_> = messages.iter().filter(|(_, count)| *count != 1).collect();
    assert!(
        wrong.is_empty(),
        "types that do not derive Eq exactly once: {wrong:?}"
    );
    for name in [
        "Reason",
        "ReasonTrail",
        "Workload",
        "TopologySpec",
        "Kind",
        "Whole",
    ] {
        assert!(found.iter().any(|(found, _)| found == name), "{name}");
    }
}

#[test]
fn the_build_reruns_when_a_proto_file_or_the_pipeline_changes() {
    // Cargo keeps what a build script printed beside its OUT_DIR: in
    // `output`, or in `run/stdout` with the newer layout of the build
    // directory.
    let beside = Path::new(env!("OUT_DIR")).parent().unwrap();
    let printed = ["output", "run/stdout"]
        .iter()
        .find_map(|name| std::fs::read_to_string(beside.join(name)).ok())
        .expect("cargo kept the build script's output");
    let reruns: BTreeSet<&str> = printed
        .lines()
        .filter_map(|line| line.strip_prefix("cargo:rerun-if-changed="))
        .collect();
    let api = crate_dir().join("proto/topsched/v1");
    assert!(reruns.contains(api.to_str().unwrap()), "{printed}");
    for file in codegen::proto_files(&api).unwrap() {
        assert!(
            reruns.contains(file.to_str().unwrap()),
            "{}",
            file.display()
        );
    }
    assert!(reruns.contains("build_support/codegen.rs"));
    let fixtures = crate_dir().join("fixtures/selftest");
    assert!(reruns.contains(fixtures.to_str().unwrap()));
    for file in codegen::proto_files(&fixtures).unwrap() {
        assert!(
            reruns.contains(file.to_str().unwrap()),
            "{}",
            file.display()
        );
    }
}
