//! The code-generation pipeline of `topsched-proto`.
//!
//! `build.rs` runs it on `proto/topsched/v1/`, and `tests/codegen.rs`
//! runs the very same code on fixtures, so what the tests check is what
//! the build does.
//!
//! 1. [`proto_files`] lists the `.proto` files of a directory.
//! 2. [`compile`] compiles them with protox, a protobuf compiler written
//!    in Rust: no `protoc` is needed, on the build machine or anywhere.
//! 3. [`eq_hash_plan`] works out which generated types can derive `Eq`
//!    and `Hash`.
//! 4. [`generate`] writes the prost messages, the tonic clients and
//!    servers and, if asked, the encoded `FileDescriptorSet`.
//!
//! # `Eq` and `Hash`
//!
//! A message can derive `Eq` and `Hash` if every field allows it: no
//! floating-point field, no map, and every message it holds can derive
//! them too. The plan is the largest set of messages for which that holds,
//! which also settles messages that hold each other.
//!
//! prost derives them by itself for part of that set: not for a message
//! with a repeated message field, such as a list of reasons, nor for one
//! that holds itself. The plan works out prost's own decision, by prost's
//! rule, and adds the attribute only where prost falls short, so no type
//! derives twice.
//!
//! prost applies an attribute given for a path to every type under that
//! path as well: an attribute for `.pkg.Outer` lands on `.pkg.Outer.Inner`
//! too. So a message gets the attribute only if no message around it
//! needs one, and a message that needs one derives only if every message
//! nested in it can, and none of them derives through prost already: the
//! attribute would derive it twice. Such a message, rare in practice, is
//! left without `Eq` and `Hash`, and [`EqHashPlan::refused`] says why. A
//! oneof is an enum of its own, and gets the attribute separately.

// Shared between a build script and a test: neither uses all of it.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use prost::Message;
use prost_types::field_descriptor_proto::{Label, Type};
use prost_types::{DescriptorProto, FieldDescriptorProto, FileDescriptorSet};

/// The name of the descriptor file `build.rs` writes to `OUT_DIR`.
pub const DESCRIPTOR_FILE: &str = "topsched_v1_descriptor.bin";

/// The attribute given to the types that can derive `Eq` and `Hash`.
pub const EQ_HASH: &str = "#[derive(Eq, Hash)]";

/// Why the pipeline stopped.
#[derive(Debug)]
pub struct CodegenError(pub String);

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodegenError {}

fn failed(what: impl fmt::Display) -> CodegenError {
    CodegenError(what.to_string())
}

/// Every `.proto` file under `dir`, at any depth, sorted by path.
///
/// # Errors
///
/// If `dir` cannot be read, or holds no `.proto` file.
pub fn proto_files(dir: &Path) -> Result<Vec<PathBuf>, CodegenError> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) -> Result<(), CodegenError> {
        let entries = std::fs::read_dir(dir)
            .map_err(|error| failed(format_args!("{}: {error}", dir.display())))?;
        for entry in entries {
            let path = entry
                .map_err(|error| failed(format_args!("{}: {error}", dir.display())))?
                .path();
            if path.is_dir() {
                walk(&path, found)?;
            } else if path.extension().is_some_and(|ext| ext == "proto") {
                found.push(path);
            }
        }
        Ok(())
    }
    let mut found = Vec::new();
    walk(dir, &mut found)?;
    if found.is_empty() {
        return Err(failed(format_args!(
            "{} holds no .proto file",
            dir.display()
        )));
    }
    found.sort();
    Ok(found)
}

/// Compiles `files`, which lie under `include_root`, with protox. The
/// result carries source information, comments included, and every
/// imported file.
///
/// # Errors
///
/// What protox says is wrong with the files.
pub fn compile(include_root: &Path, files: &[PathBuf]) -> Result<FileDescriptorSet, CodegenError> {
    protox::compile(files, [include_root]).map_err(|error| failed(format_args!("{error:?}")))
}

/// Which generated types derive `Eq` and `Hash`. See the
/// [module documentation](self#eq-and-hash).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EqHashPlan {
    /// Every message that derives, by fully qualified name, such as
    /// `.topsched.v1.Label`.
    pub derivable: BTreeSet<String>,
    /// The messages of `derivable` that prost derives for by itself.
    pub by_prost: BTreeSet<String>,
    /// The messages that are given the attribute: those of `derivable`
    /// that prost does not derive for, and that no message given the
    /// attribute encloses. The others get it from the message around them.
    pub message_attributes: BTreeSet<String>,
    /// Every real oneof that derives, as `.package.Message.oneof_name`.
    pub derivable_oneofs: BTreeSet<String>,
    /// The oneofs that are given the attribute: those of
    /// `derivable_oneofs` that prost does not derive for.
    pub oneof_attributes: BTreeSet<String>,
    /// Every message that does not derive, with the reason.
    pub refused: BTreeMap<String, String>,
}

struct MessageInfo<'a> {
    descriptor: &'a DescriptorProto,
    parent: Option<String>,
    children: Vec<String>,
    map_entry: bool,
}

fn collect<'a>(
    prefix: &str,
    parent: Option<&str>,
    messages: &'a [DescriptorProto],
    into: &mut BTreeMap<String, MessageInfo<'a>>,
) -> Vec<String> {
    let mut names = Vec::new();
    for message in messages {
        let name = format!("{prefix}.{}", message.name());
        let children = collect(&name, Some(&name), &message.nested_type, into);
        let map_entry = message
            .options
            .as_ref()
            .is_some_and(|options| options.map_entry());
        into.insert(
            name.clone(),
            MessageInfo {
                descriptor: message,
                parent: parent.map(str::to_owned),
                children,
                map_entry,
            },
        );
        names.push(name);
    }
    names
}

/// prost's own decision, by prost's own rule (`prost-build`'s
/// `Context::can_message_derive_eq`): every field a scalar other than a
/// floating-point number, or a single message that does not lead back to
/// the message holding it and that derives by the same rule.
struct ProstRule<'a> {
    messages: &'a BTreeMap<String, MessageInfo<'a>>,
}

impl ProstRule<'_> {
    /// Whether `to` can be reached from `from` through fields that hold a
    /// single message: prost's `MessageGraph::is_nested(from, to)`.
    fn reaches(&self, from: &str, to: &str) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![from.to_owned()];
        while let Some(name) = stack.pop() {
            if name == to {
                return true;
            }
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(info) = self.messages.get(&name) {
                for field in &info.descriptor.field {
                    if field.r#type() == Type::Message && field.label() != Label::Repeated {
                        stack.push(field.type_name().to_owned());
                    }
                }
            }
        }
        false
    }

    fn field(&self, message: &str, field: &FieldDescriptorProto) -> bool {
        match field.r#type() {
            Type::Message => {
                field.label() != Label::Repeated
                    && !self.reaches(field.type_name(), message)
                    && self.message(field.type_name())
            }
            Type::Double | Type::Float | Type::Group => false,
            _ => true,
        }
    }

    fn message(&self, message: &str) -> bool {
        self.messages.get(message).is_some_and(|info| {
            info.descriptor
                .field
                .iter()
                .all(|field| self.field(message, field))
        })
    }
}

/// The members of every real oneof of `message`, by oneof name. The
/// oneof of one that proto3 `optional` makes is left out: prost turns it
/// into an `Option`, not an enum.
fn oneofs(message: &DescriptorProto) -> Vec<(String, Vec<&FieldDescriptorProto>)> {
    message
        .oneof_decl
        .iter()
        .enumerate()
        .filter_map(|(index, oneof)| {
            let members: Vec<_> = message
                .field
                .iter()
                .filter(|field| field.oneof_index == i32::try_from(index).ok())
                .collect();
            let synthetic = !members.is_empty() && members.iter().all(|f| f.proto3_optional());
            (!synthetic).then(|| (oneof.name().to_owned(), members))
        })
        .collect()
}

/// Works out which messages derive `Eq` and `Hash`, and where the
/// attributes go.
#[must_use]
pub fn eq_hash_plan(fds: &FileDescriptorSet) -> EqHashPlan {
    let mut messages = BTreeMap::new();
    for file in &fds.file {
        let prefix = if file.package().is_empty() {
            String::new()
        } else {
            format!(".{}", file.package())
        };
        collect(&prefix, None, &file.message_type, &mut messages);
    }
    let prost = ProstRule {
        messages: &messages,
    };
    let by_prost: BTreeSet<String> = messages
        .iter()
        .filter(|(name, info)| !info.map_entry && prost.message(name))
        .map(|(name, _)| name.clone())
        .collect();
    let descendants = |name: &str| -> Vec<String> {
        let mut all = Vec::new();
        let mut stack = messages[name].children.clone();
        while let Some(child) = stack.pop() {
            stack.extend(messages[&child].children.iter().cloned());
            all.push(child);
        }
        all
    };

    let mut refused = BTreeMap::new();
    for (name, info) in &messages {
        if info.map_entry {
            refused.insert(name.clone(), "a map entry has no struct".to_owned());
        }
    }
    // Start from every message prost turns into a struct, and take out
    // what cannot derive until nothing changes: the largest set that holds.
    let mut derivable: BTreeSet<String> = messages
        .iter()
        .filter(|(_, info)| !info.map_entry)
        .map(|(name, _)| name.clone())
        .collect();
    let field_refusal = |derivable: &BTreeSet<String>, field: &FieldDescriptorProto| match field
        .r#type()
    {
        Type::Double | Type::Float => {
            Some(format!("field {} is a floating-point number", field.name()))
        }
        Type::Group => Some(format!("field {} is a group", field.name())),
        Type::Message if !derivable.contains(field.type_name()) => {
            let held = field.type_name();
            Some(match messages.get(held) {
                Some(info) if info.map_entry => format!("field {} is a map", field.name()),
                Some(_) => format!("field {} holds {held}, which does not derive", field.name()),
                None => format!(
                    "field {} holds {held}, which is not generated here",
                    field.name()
                ),
            })
        }
        _ => None,
    };
    loop {
        let mut out = Vec::new();
        for name in &derivable {
            let info = &messages[name];
            let mut why = info
                .descriptor
                .field
                .iter()
                .find_map(|field| field_refusal(&derivable, field));
            if why.is_none() && !by_prost.contains(name) {
                // It needs the attribute, which lands on everything
                // nested in it.
                why = descendants(name).into_iter().find_map(|nested| {
                    if !derivable.contains(&nested) {
                        Some(format!("nested message {nested} does not derive"))
                    } else if by_prost.contains(&nested) {
                        Some(format!(
                            "nested message {nested} derives through prost already, and the \
                             attribute this message needs would derive it twice"
                        ))
                    } else {
                        None
                    }
                });
            }
            if let Some(why) = why {
                out.push((name.clone(), why));
            }
        }
        if out.is_empty() {
            break;
        }
        for (name, why) in out {
            derivable.remove(&name);
            refused.insert(name, why);
        }
    }

    let mut plan = EqHashPlan {
        refused,
        ..EqHashPlan::default()
    };
    let needs = |name: &str| derivable.contains(name) && !by_prost.contains(name);
    for (name, info) in &messages {
        if info.map_entry {
            continue;
        }
        if needs(name) {
            let mut ancestor = info.parent.as_deref();
            let mut covered = false;
            while let Some(outer) = ancestor {
                covered |= needs(outer);
                ancestor = messages[outer].parent.as_deref();
            }
            if !covered {
                plan.message_attributes.insert(name.clone());
            }
        }
        for (oneof, members) in oneofs(info.descriptor) {
            let path = format!("{name}.{oneof}");
            if members
                .iter()
                .all(|field| field_refusal(&derivable, field).is_none())
            {
                if !members.iter().all(|field| prost.field(name, field)) {
                    plan.oneof_attributes.insert(path.clone());
                }
                plan.derivable_oneofs.insert(path);
            }
        }
    }
    plan.by_prost = by_prost;
    plan.derivable = derivable;
    plan
}

/// What [`generate`] wrote.
#[derive(Debug)]
pub struct Generated {
    /// The `Eq` and `Hash` plan the code was generated with.
    pub plan: EqHashPlan,
    /// The encoded descriptor set, if one was asked for.
    pub descriptor: Option<PathBuf>,
    /// The Rust files written, one per package.
    pub rust_files: Vec<PathBuf>,
}

/// Generates the prost messages and the tonic clients and servers of
/// every service in `fds` into `out_dir`, one `<package>.rs` per package,
/// and writes `fds` itself, encoded, to `out_dir/<descriptor_name>` if a
/// name is given.
///
/// With `transport`, clients also get the constructors that open a
/// connection, which need tonic's `transport` feature.
///
/// # Errors
///
/// If a file cannot be written or prost refuses the descriptors.
pub fn generate(
    fds: FileDescriptorSet,
    out_dir: &Path,
    descriptor_name: Option<&str>,
    transport: bool,
) -> Result<Generated, CodegenError> {
    let plan = eq_hash_plan(&fds);
    let descriptor = match descriptor_name {
        Some(name) => {
            let path = out_dir.join(name);
            std::fs::write(&path, fds.encode_to_vec())
                .map_err(|error| failed(format_args!("{}: {error}", path.display())))?;
            Some(path)
        }
        None => None,
    };
    let packages: BTreeSet<String> = fds
        .file
        .iter()
        .filter(|file| !file.package().starts_with("google.protobuf"))
        .map(|file| file.package().to_owned())
        .collect();

    let mut builder = tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .build_transport(transport)
        .emit_rerun_if_changed(false)
        .out_dir(out_dir);
    for message in &plan.message_attributes {
        builder = builder.message_attribute(message, EQ_HASH);
    }
    for oneof in &plan.oneof_attributes {
        builder = builder.enum_attribute(oneof, EQ_HASH);
    }
    builder
        .compile_fds(fds)
        .map_err(|error| failed(format_args!("code generation: {error}")))?;

    Ok(Generated {
        plan,
        descriptor,
        rust_files: packages
            .iter()
            .map(|package| out_dir.join(format!("{package}.rs")))
            .collect(),
    })
}
