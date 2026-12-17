//! The schema's rules as code: a linter and a lock, both run on a
//! compiled `FileDescriptorSet`.
//!
//! The tests run them on the API, where they must find nothing, and on
//! fixtures that break one rule each, where they must find exactly that:
//! so the rules themselves are tested, and a rule that stopped working
//! would not go unnoticed.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use prost::Message;
use prost_types::field_descriptor_proto::{Label, Type};
use prost_types::source_code_info::Location;
use prost_types::{
    DescriptorProto, EnumDescriptorProto, FieldDescriptorProto, FileDescriptorProto,
    FileDescriptorSet, ServiceDescriptorProto,
};

/// The package of the API.
pub const PACKAGE: &str = "topsched.v1";

/// The API's compiled schema, as the build wrote it.
pub fn api() -> FileDescriptorSet {
    FileDescriptorSet::decode(topsched_proto::FILE_DESCRIPTOR_SET).expect("the descriptor decodes")
}

/// Compiles `files`, `(path, text)` pairs relative to an include root,
/// with protox, the compiler the build uses.
pub fn compile(files: &[(&str, &str)]) -> FileDescriptorSet {
    try_compile(files).unwrap_or_else(|error| panic!("the fixture does not compile: {error}"))
}

/// [`compile`], with protox's error.
pub fn try_compile(files: &[(&str, &str)]) -> Result<FileDescriptorSet, String> {
    let root = tempfile::tempdir().unwrap();
    for (path, text) in files {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
    }
    let names: Vec<&Path> = files.iter().map(|(path, _)| Path::new(*path)).collect();
    protox::compile(names, [root.path()]).map_err(|error| format!("{error:?}"))
}

// ---------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------

pub fn is_pascal_case(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_uppercase()) && chars.all(|c| c.is_ascii_alphanumeric())
}

pub fn is_lower_snake_case(name: &str) -> bool {
    !name.is_empty()
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name.split('_').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        })
}

pub fn is_upper_snake_case(name: &str) -> bool {
    !name.is_empty()
        && name.starts_with(|c: char| c.is_ascii_uppercase())
        && name.split('_').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        })
}

/// `ReasonCode` as `REASON_CODE`, `HTTPStatus` as `HTTP_STATUS`, the way
/// buf derives the prefix of an enum's values.
pub fn upper_snake(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::new();
    for (index, &c) in chars.iter().enumerate() {
        if index > 0 && c.is_ascii_uppercase() {
            let before = chars[index - 1];
            let after_is_lower = chars.get(index + 1).is_some_and(char::is_ascii_lowercase);
            if before.is_ascii_lowercase()
                || before.is_ascii_digit()
                || (before.is_ascii_uppercase() && after_is_lower)
            {
                out.push('_');
            }
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

// ---------------------------------------------------------------------
// The linter
// ---------------------------------------------------------------------

/// One place where the schema breaks a rule.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Finding {
    /// The rule, named as buf names it where buf has it.
    pub rule: &'static str,
    /// The element, by fully qualified name, or the file.
    pub element: String,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}: {}", self.rule, self.element, self.message)
    }
}

/// The last word of a field's name that says the field is a quantity
/// with no unit, or with a unit the core does not use.
const UNIT_WORDS: [&str; 39] = [
    "at",
    "time",
    "timestamp",
    "date",
    "duration",
    "timeout",
    "interval",
    "ttl",
    "deadline",
    "delay",
    "latency",
    "period",
    "age",
    "s",
    "sec",
    "secs",
    "second",
    "seconds",
    "us",
    "ns",
    "min",
    "mins",
    "minute",
    "minutes",
    "hour",
    "hours",
    "kb",
    "mb",
    "gb",
    "kib",
    "gib",
    "bytes",
    "bps",
    "kbps",
    "gbps",
    "bandwidth",
    "memory",
    "ratio",
    "percent",
];

/// More words of the same kind.
const MORE_UNIT_WORDS: [&str; 2] = ["pct", "fraction"];

/// Fields in basis points that are `uint64`, not `uint32`, and why. A
/// ratio fits 32 bits; these are not ratios of a whole. The list is the
/// schema's only exception to a rule, and `tests/contract_hygiene.rs`
/// checks that every entry is still there and still needs it.
pub const WIDE_BASIS_POINTS: &[(&str, &str)] = &[(
    "topsched.v1.GetQueueStatusResponse.standing_bp",
    "the core's fair-share standing is a u64 that is not capped at 10000: a queue far over its \
     weighted share stands at many times it",
)];

fn is_numeric(kind: Type) -> bool {
    matches!(
        kind,
        Type::Int32
            | Type::Int64
            | Type::Uint32
            | Type::Uint64
            | Type::Sint32
            | Type::Sint64
            | Type::Fixed32
            | Type::Fixed64
            | Type::Sfixed32
            | Type::Sfixed64
            | Type::Double
            | Type::Float
    )
}

fn type_label(kind: Type) -> &'static str {
    match kind {
        Type::Double => "double",
        Type::Float => "float",
        Type::Int64 => "int64",
        Type::Uint64 => "uint64",
        Type::Int32 => "int32",
        Type::Fixed64 => "fixed64",
        Type::Fixed32 => "fixed32",
        Type::Bool => "bool",
        Type::String => "string",
        Type::Group => "group",
        Type::Message => "message",
        Type::Bytes => "bytes",
        Type::Uint32 => "uint32",
        Type::Enum => "enum",
        Type::Sfixed32 => "sfixed32",
        Type::Sfixed64 => "sfixed64",
        Type::Sint32 => "sint32",
        Type::Sint64 => "sint64",
    }
}

struct Linter<'a> {
    package: &'a str,
    comments: BTreeMap<Vec<i32>, String>,
    map_entries: &'a BTreeSet<String>,
    findings: Vec<Finding>,
}

impl Linter<'_> {
    fn find(&mut self, rule: &'static str, element: &str, message: impl Into<String>) {
        self.findings.push(Finding {
            rule,
            element: element.to_owned(),
            message: message.into(),
        });
    }

    fn comment(&mut self, path: &[i32], element: &str, what: &str) {
        let documented = self
            .comments
            .get(path)
            .is_some_and(|text| !text.trim().is_empty());
        if !documented {
            self.find(
                "COMMENTS",
                element,
                format!("the {what} has no leading comment"),
            );
        }
    }

    fn message(&mut self, message: &DescriptorProto, scope: &str, path: Vec<i32>) {
        let name = format!("{scope}.{}", message.name());
        let element = &name[1..];
        if !is_pascal_case(message.name()) {
            self.find(
                "MESSAGE_PASCAL_CASE",
                element,
                "message names are PascalCase",
            );
        }
        self.comment(&path, element, "message");
        if message.options.is_some() {
            self.find("NO_OPTIONS", element, "the message sets options");
        }
        let reserved_numbers: i32 = message
            .reserved_range
            .iter()
            .map(|range| range.end() - range.start())
            .sum();
        if usize::try_from(reserved_numbers).ok() != Some(message.reserved_name.len()) {
            self.find(
                "RESERVED_BY_NAME",
                element,
                format!(
                    "{reserved_numbers} field numbers and {} names are reserved: a removed \
                     field is reserved by number and by name",
                    message.reserved_name.len()
                ),
            );
        }

        for (index, field) in message.field.iter().enumerate() {
            let mut field_path = path.clone();
            field_path.extend([2, index as i32]);
            self.field(field, &name, &field_path);
        }
        for (index, oneof) in message.oneof_decl.iter().enumerate() {
            let synthetic = message
                .field
                .iter()
                .any(|field| field.oneof_index == Some(index as i32) && field.proto3_optional());
            if synthetic {
                continue;
            }
            let element = format!("{element}.{}", oneof.name());
            if !is_lower_snake_case(oneof.name()) {
                self.find(
                    "ONEOF_LOWER_SNAKE_CASE",
                    &element,
                    "oneof names are lower_snake_case",
                );
            }
            let mut oneof_path = path.clone();
            oneof_path.extend([8, index as i32]);
            self.comment(&oneof_path, &element, "oneof");
        }
        for (index, nested) in message.nested_type.iter().enumerate() {
            if self
                .map_entries
                .contains(&format!("{name}.{}", nested.name()))
            {
                continue;
            }
            let mut nested_path = path.clone();
            nested_path.extend([3, index as i32]);
            self.message(nested, &name, nested_path);
        }
        for (index, nested) in message.enum_type.iter().enumerate() {
            let mut nested_path = path.clone();
            nested_path.extend([4, index as i32]);
            self.enumeration(nested, &name, nested_path);
        }
    }

    fn field(&mut self, field: &FieldDescriptorProto, scope: &str, path: &[i32]) {
        let element = format!("{}.{}", &scope[1..], field.name());
        let element = element.as_str();
        let name = field.name();
        let kind = field.r#type();
        if !is_lower_snake_case(name) {
            self.find(
                "FIELD_LOWER_SNAKE_CASE",
                element,
                "field names are lower_snake_case",
            );
        }
        self.comment(path, element, "field");
        if field.options.is_some() {
            self.find("NO_OPTIONS", element, "the field sets options");
        }
        if matches!(kind, Type::Double | Type::Float) {
            self.find(
                "NO_FLOAT",
                element,
                format!(
                    "a {} field: use an integer in the field's unit",
                    type_label(kind)
                ),
            );
        }
        if kind == Type::Message && self.map_entries.contains(field.type_name()) {
            self.find(
                "NO_MAP",
                element,
                "a map field: use a repeated field of entries, sorted by key",
            );
        }
        if field.type_name().starts_with(".google.protobuf.") {
            self.find(
                "NO_WELL_KNOWN_TYPES",
                element,
                format!(
                    "holds {}: times and durations are uint64 milliseconds",
                    &field.type_name()[1..]
                ),
            );
        }
        if field.proto3_optional() && kind == Type::Message {
            self.find(
                "OPTIONAL_SCALAR",
                element,
                "`optional` on a message field: a message field has presence already",
            );
        }

        let last = name.rsplit('_').next().unwrap_or(name);
        let want = |want: Type, unit: &str, linter: &mut Self| {
            if kind != want {
                linter.find(
                    "UNIT_TYPE",
                    element,
                    format!(
                        "a field in {unit} is {}, not {}",
                        type_label(want),
                        type_label(kind)
                    ),
                );
            }
        };
        match last {
            "ms" => want(Type::Uint64, "milliseconds (`_ms`)", self),
            "mbps" => want(Type::Uint64, "megabits a second (`_mbps`)", self),
            "mib" => want(Type::Uint64, "mebibytes (`_mib`)", self),
            "bp" if WIDE_BASIS_POINTS.iter().any(|(wide, _)| *wide == element) => want(
                Type::Uint64,
                "basis points that are not capped (listed in WIDE_BASIS_POINTS)",
                self,
            ),
            "bp" => want(Type::Uint32, "basis points (`_bp`)", self),
            "revision" | "epoch" => want(Type::Uint64, "revisions and epochs", self),
            "id" | "ids" if !matches!(kind, Type::String | Type::Uint32) => self.find(
                "ID_TYPE",
                element,
                format!(
                    "an ID is a string (a name ID) or a uint32 (a numeric ID), not {}",
                    type_label(kind)
                ),
            ),
            word if is_numeric(kind)
                && (UNIT_WORDS.contains(&word) || MORE_UNIT_WORDS.contains(&word)) =>
            {
                self.find(
                    "UNIT_SUFFIX",
                    element,
                    format!(
                        "`{word}` is a quantity without the core's unit: end the name in `_ms`, \
                         `_mbps`, `_mib` or `_bp`"
                    ),
                );
            }
            _ => {}
        }
    }

    fn enumeration(&mut self, enumeration: &EnumDescriptorProto, scope: &str, path: Vec<i32>) {
        let element = format!("{}.{}", &scope[1..], enumeration.name());
        if !is_pascal_case(enumeration.name()) {
            self.find("ENUM_PASCAL_CASE", &element, "enum names are PascalCase");
        }
        self.comment(&path, &element, "enum");
        if let Some(options) = &enumeration.options {
            if options.allow_alias() {
                self.find("ENUM_NO_ALLOW_ALIAS", &element, "the enum allows aliases");
            } else {
                self.find("NO_OPTIONS", &element, "the enum sets options");
            }
        }
        let prefix = format!("{}_", upper_snake(enumeration.name()));
        match enumeration.value.first() {
            Some(first) if first.number() == 0 => {
                if first.name() != format!("{prefix}UNSPECIFIED") {
                    self.find(
                        "ENUM_ZERO_VALUE_SUFFIX",
                        &element,
                        format!(
                            "the zero value is {}, not {prefix}UNSPECIFIED",
                            first.name()
                        ),
                    );
                }
            }
            _ => self.find(
                "ENUM_FIRST_VALUE_ZERO",
                &element,
                format!("the first value is not {prefix}UNSPECIFIED = 0"),
            ),
        }
        let mut numbers = BTreeSet::new();
        for (index, value) in enumeration.value.iter().enumerate() {
            let value_element = format!("{element}.{}", value.name());
            if !is_upper_snake_case(value.name()) {
                self.find(
                    "ENUM_VALUE_UPPER_SNAKE_CASE",
                    &value_element,
                    "enum values are UPPER_SNAKE_CASE",
                );
            }
            if !value.name().starts_with(&prefix) || value.name().len() == prefix.len() {
                self.find(
                    "ENUM_VALUE_PREFIX",
                    &value_element,
                    format!("enum values start with {prefix}"),
                );
            }
            if !numbers.insert(value.number()) {
                self.find(
                    "ENUM_NO_ALLOW_ALIAS",
                    &value_element,
                    format!("number {} is used twice", value.number()),
                );
            }
            if value.options.is_some() {
                self.find("NO_OPTIONS", &value_element, "the value sets options");
            }
            let mut value_path = path.clone();
            value_path.extend([2, index as i32]);
            self.comment(&value_path, &value_element, "enum value");
        }
    }

    fn service(
        &mut self,
        service: &ServiceDescriptorProto,
        path: Vec<i32>,
        used: &mut BTreeMap<String, Vec<String>>,
    ) {
        let element = format!("{}.{}", self.package, service.name());
        if !is_pascal_case(service.name()) {
            self.find(
                "SERVICE_PASCAL_CASE",
                &element,
                "service names are PascalCase",
            );
        }
        if !service.name().ends_with("Service") || service.name() == "Service" {
            self.find("SERVICE_SUFFIX", &element, "service names end in Service");
        }
        self.comment(&path, &element, "service");
        if service.options.is_some() {
            self.find("NO_OPTIONS", &element, "the service sets options");
        }
        for (index, method) in service.method.iter().enumerate() {
            let method_element = format!("{element}.{}", method.name());
            if !is_pascal_case(method.name()) {
                self.find(
                    "RPC_PASCAL_CASE",
                    &method_element,
                    "RPC names are PascalCase",
                );
            }
            let mut method_path = path.clone();
            method_path.extend([2, index as i32]);
            self.comment(&method_path, &method_element, "RPC");
            if method.options.is_some() {
                self.find("NO_OPTIONS", &method_element, "the RPC sets options");
            }
            let request = format!(".{}.{}Request", self.package, method.name());
            let response = format!(".{}.{}Response", self.package, method.name());
            if method.input_type() != request {
                self.find(
                    "RPC_REQUEST_STANDARD_NAME",
                    &method_element,
                    format!("takes {}, not {}", &method.input_type()[1..], &request[1..]),
                );
            }
            if method.output_type() != response {
                self.find(
                    "RPC_RESPONSE_STANDARD_NAME",
                    &method_element,
                    format!(
                        "returns {}, not {}",
                        &method.output_type()[1..],
                        &response[1..]
                    ),
                );
            }
            for message in [method.input_type(), method.output_type()] {
                used.entry(message.to_owned())
                    .or_default()
                    .push(method_element.clone());
            }
        }
    }
}

fn map_entries(fds: &FileDescriptorSet) -> BTreeSet<String> {
    fn walk(scope: &str, messages: &[DescriptorProto], into: &mut BTreeSet<String>) {
        for message in messages {
            let name = format!("{scope}.{}", message.name());
            if message.options.as_ref().is_some_and(|o| o.map_entry()) {
                into.insert(name.clone());
            }
            walk(&name, &message.nested_type, into);
        }
    }
    let mut entries = BTreeSet::new();
    for file in &fds.file {
        walk(
            &format!(".{}", file.package()),
            &file.message_type,
            &mut entries,
        );
    }
    entries
}

fn comments(file: &FileDescriptorProto) -> BTreeMap<Vec<i32>, String> {
    file.source_code_info
        .iter()
        .flat_map(|info| info.location.iter())
        .filter_map(|location: &Location| {
            location
                .leading_comments
                .clone()
                .map(|text| (location.path.clone(), text))
        })
        .collect()
}

/// Every message and enum of `fds`, by fully qualified name, with the
/// file that declares it.
fn declarations(fds: &FileDescriptorSet) -> BTreeMap<String, &str> {
    fn walk<'a>(
        scope: &str,
        file: &'a str,
        messages: &[DescriptorProto],
        into: &mut BTreeMap<String, &'a str>,
    ) {
        for message in messages {
            let name = format!("{scope}.{}", message.name());
            for nested in &message.enum_type {
                into.insert(format!("{name}.{}", nested.name()), file);
            }
            walk(&name, file, &message.nested_type, into);
            into.insert(name, file);
        }
    }
    let mut declared = BTreeMap::new();
    for file in &fds.file {
        let scope = format!(".{}", file.package());
        for enumeration in &file.enum_type {
            declared.insert(format!("{scope}.{}", enumeration.name()), file.name());
        }
        walk(&scope, file.name(), &file.message_type, &mut declared);
    }
    declared
}

/// Every type a file refers to: in its fields, at any depth, and in its
/// RPCs.
fn referenced_types(file: &FileDescriptorProto) -> BTreeSet<String> {
    fn walk(messages: &[DescriptorProto], into: &mut BTreeSet<String>) {
        for message in messages {
            for field in &message.field {
                if !field.type_name().is_empty() {
                    into.insert(field.type_name().to_owned());
                }
            }
            walk(&message.nested_type, into);
        }
    }
    let mut referenced = BTreeSet::new();
    walk(&file.message_type, &mut referenced);
    for method in file
        .service
        .iter()
        .flat_map(|service| service.method.iter())
    {
        referenced.insert(method.input_type().to_owned());
        referenced.insert(method.output_type().to_owned());
    }
    referenced
}

/// Every place where the files of `package` in `fds` break the schema's
/// rules. Files of other packages, imports, are not looked at.
pub fn lint(fds: &FileDescriptorSet, package: &str) -> Vec<Finding> {
    let entries = map_entries(fds);
    let declared_in = declarations(fds);
    let mut findings = Vec::new();
    let mut used: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let directory = format!("{}/", package.replace('.', "/"));
    for file in fds.file.iter().filter(|file| {
        file.package() == package || {
            // A file of the package's directory that names another package.
            file.name().starts_with(&directory)
        }
    }) {
        let mut linter = Linter {
            package,
            comments: comments(file),
            map_entries: &entries,
            findings: Vec::new(),
        };
        let name = file.name();
        if file.syntax() != "proto3" {
            linter.find(
                "SYNTAX_PROTO3",
                name,
                format!("syntax is {:?}", file.syntax()),
            );
        }
        if file.package() != package {
            linter.find(
                "PACKAGE",
                name,
                format!("package is {:?}, not {package}", file.package()),
            );
        }
        let base = name.strip_prefix(&directory);
        match base {
            Some(base) if !base.contains('/') => {
                let stem = base.strip_suffix(".proto").unwrap_or(base);
                if !is_lower_snake_case(stem) || !base.ends_with(".proto") {
                    linter.find(
                        "FILE_LOWER_SNAKE_CASE",
                        name,
                        "file names are lower_snake_case.proto",
                    );
                }
            }
            _ => linter.find(
                "PACKAGE_DIRECTORY_MATCH",
                name,
                format!("the files of {package} are directly in {directory}"),
            ),
        }
        if file.options.is_some() {
            linter.find(
                "NO_OPTIONS",
                name,
                "the file sets options: options are set only where the code generator needs them, \
                 and prost needs none",
            );
        }
        if !file.public_dependency.is_empty() {
            linter.find("IMPORT_NO_PUBLIC", name, "a public import");
        }
        if !file.weak_dependency.is_empty() {
            linter.find("IMPORT_NO_WEAK", name, "a weak import");
        }
        let uses: BTreeSet<&str> = referenced_types(file)
            .iter()
            .filter_map(|name| declared_in.get(name.as_str()).copied())
            .collect();
        for dependency in &file.dependency {
            if !uses.contains(dependency.as_str()) {
                linter.find(
                    "IMPORT_USED",
                    name,
                    format!("imports {dependency} and uses nothing it declares"),
                );
            }
            if dependency.starts_with("google/protobuf/") {
                linter.find(
                    "NO_WELL_KNOWN_TYPES",
                    name,
                    format!("imports {dependency}: times and durations are uint64 milliseconds"),
                );
            }
        }
        let scope = format!(".{}", file.package());
        for (index, message) in file.message_type.iter().enumerate() {
            linter.message(message, &scope, vec![4, index as i32]);
        }
        for (index, enumeration) in file.enum_type.iter().enumerate() {
            linter.enumeration(enumeration, &scope, vec![5, index as i32]);
        }
        for (index, service) in file.service.iter().enumerate() {
            linter.service(service, vec![6, index as i32], &mut used);
        }
        findings.extend(linter.findings);
    }
    for (message, users) in used {
        if users.len() > 1 {
            findings.push(Finding {
                rule: "RPC_REQUEST_RESPONSE_UNIQUE",
                element: message[1..].to_owned(),
                message: format!("used by more than one RPC: {}", users.join(", ")),
            });
        }
    }
    findings.sort();
    findings
}

// ---------------------------------------------------------------------
// The lock
// ---------------------------------------------------------------------

/// What can be locked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    File,
    Message,
    Field,
    Enum,
    Value,
    Service,
    Rpc,
}

impl Kind {
    fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "file" => Self::File,
            "message" => Self::Message,
            "field" => Self::Field,
            "enum" => Self::Enum,
            "value" => Self::Value,
            "service" => Self::Service,
            "rpc" => Self::Rpc,
            _ => return None,
        })
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Message => "message",
            Self::Field => "field",
            Self::Enum => "enum",
            Self::Value => "value",
            Self::Service => "service",
            Self::Rpc => "rpc",
        }
    }
}

/// One line of a lock: what an element is, and everything about it that
/// must not change.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    kind: Kind,
    name: String,
    /// For a field or a value, its number; unused otherwise.
    number: i32,
    /// The rest of the line.
    detail: Vec<String>,
}

impl Entry {
    fn key(&self) -> (Kind, String) {
        (self.kind, self.name.clone())
    }

    fn line(&self) -> String {
        let mut parts = vec![self.kind.as_str().to_owned(), self.name.clone()];
        if matches!(self.kind, Kind::Field | Kind::Value) {
            parts.push(self.number.to_string());
        }
        parts.extend(self.detail.iter().cloned());
        parts.join("\t")
    }

    fn parse(line: &str) -> Result<Self, String> {
        let parts: Vec<&str> = line.split('\t').collect();
        let kind = parts
            .first()
            .and_then(|kind| Kind::parse(kind))
            .ok_or_else(|| format!("no kind of element: {line:?}"))?;
        let name = parts
            .get(1)
            .ok_or_else(|| format!("no name: {line:?}"))?
            .to_string();
        let (number, rest) = if matches!(kind, Kind::Field | Kind::Value) {
            let number = parts
                .get(2)
                .and_then(|number| number.parse().ok())
                .ok_or_else(|| format!("no number: {line:?}"))?;
            (number, &parts[3..])
        } else {
            (0, &parts[2..])
        };
        Ok(Self {
            kind,
            name,
            number,
            detail: rest.iter().map(|part| (*part).to_owned()).collect(),
        })
    }
}

/// A message as the lock needs to know it.
#[derive(Default)]
struct MessageShape {
    file: String,
    fields: BTreeMap<String, Entry>,
    numbers: BTreeMap<i32, String>,
    reserved_numbers: Vec<(i32, i32)>,
    reserved_names: BTreeSet<String>,
}

/// An enum as the lock needs to know it.
#[derive(Default)]
struct EnumShape {
    file: String,
    values: BTreeMap<String, Entry>,
    numbers: BTreeMap<i32, String>,
    /// Inclusive at both ends, as enums reserve.
    reserved_numbers: Vec<(i32, i32)>,
    reserved_names: BTreeSet<String>,
}

/// The schema as the lock sees it.
#[derive(Default)]
struct Shape {
    /// Every entry, in declaration order.
    entries: Vec<Entry>,
    files: BTreeSet<String>,
    messages: BTreeMap<String, MessageShape>,
    enums: BTreeMap<String, EnumShape>,
    services: BTreeMap<String, (String, BTreeMap<String, Entry>)>,
}

fn field_entry(message: &str, field: &FieldDescriptorProto, owner: &DescriptorProto) -> Entry {
    let label = if field.label() == Label::Repeated {
        "repeated"
    } else if field.proto3_optional() {
        "optional"
    } else {
        "singular"
    };
    let kind = field.r#type();
    let type_text = match kind {
        Type::Message | Type::Enum => format!("{} {}", type_label(kind), field.type_name()),
        other => type_label(other).to_owned(),
    };
    let oneof = field
        .oneof_index
        .filter(|_| !field.proto3_optional())
        .and_then(|index| owner.oneof_decl.get(index as usize))
        .map_or_else(|| "-".to_owned(), |oneof| format!("oneof {}", oneof.name()));
    Entry {
        kind: Kind::Field,
        name: format!("{message}.{}", field.name()),
        number: field.number(),
        detail: vec![label.to_owned(), type_text, oneof],
    }
}

fn shape_of(fds: &FileDescriptorSet, package: &str) -> Shape {
    fn message(
        shape: &mut Shape,
        file: &str,
        scope: &str,
        descriptor: &DescriptorProto,
        entries: &BTreeSet<String>,
    ) {
        let name = format!("{scope}.{}", descriptor.name());
        if entries.contains(&name) {
            return;
        }
        shape.entries.push(Entry {
            kind: Kind::Message,
            name: name.clone(),
            number: 0,
            detail: vec![file.to_owned()],
        });
        let mut message_shape = MessageShape {
            file: file.to_owned(),
            reserved_numbers: descriptor
                .reserved_range
                .iter()
                .map(|range| (range.start(), range.end()))
                .collect(),
            reserved_names: descriptor.reserved_name.iter().cloned().collect(),
            ..MessageShape::default()
        };
        for field in &descriptor.field {
            let entry = field_entry(&name, field, descriptor);
            shape.entries.push(entry.clone());
            message_shape
                .numbers
                .insert(field.number(), field.name().to_owned());
            message_shape.fields.insert(field.name().to_owned(), entry);
        }
        shape.messages.insert(name.clone(), message_shape);
        for nested in &descriptor.nested_type {
            message(shape, file, &name, nested, entries);
        }
        for nested in &descriptor.enum_type {
            enumeration(shape, file, &name, nested);
        }
    }

    fn enumeration(shape: &mut Shape, file: &str, scope: &str, descriptor: &EnumDescriptorProto) {
        let name = format!("{scope}.{}", descriptor.name());
        shape.entries.push(Entry {
            kind: Kind::Enum,
            name: name.clone(),
            number: 0,
            detail: vec![file.to_owned()],
        });
        let mut enum_shape = EnumShape {
            file: file.to_owned(),
            reserved_numbers: descriptor
                .reserved_range
                .iter()
                .map(|range| (range.start(), range.end()))
                .collect(),
            reserved_names: descriptor.reserved_name.iter().cloned().collect(),
            ..EnumShape::default()
        };
        for value in &descriptor.value {
            let entry = Entry {
                kind: Kind::Value,
                name: format!("{name}.{}", value.name()),
                number: value.number(),
                detail: Vec::new(),
            };
            shape.entries.push(entry.clone());
            enum_shape
                .numbers
                .insert(value.number(), value.name().to_owned());
            enum_shape.values.insert(value.name().to_owned(), entry);
        }
        shape.enums.insert(name, enum_shape);
    }

    let entries = map_entries(fds);
    let mut shape = Shape::default();
    for file in fds.file.iter().filter(|file| file.package() == package) {
        let name = file.name().to_owned();
        // A file is published once it declares something: an empty file
        // laid out for an area to come may still be moved or dropped.
        let declares =
            !file.message_type.is_empty() || !file.enum_type.is_empty() || !file.service.is_empty();
        if declares {
            shape.entries.push(Entry {
                kind: Kind::File,
                name: name.clone(),
                number: 0,
                detail: Vec::new(),
            });
        }
        shape.files.insert(name.clone());
        let scope = format!(".{package}");
        for descriptor in &file.message_type {
            message(&mut shape, &name, &scope, descriptor, &entries);
        }
        for descriptor in &file.enum_type {
            enumeration(&mut shape, &name, &scope, descriptor);
        }
        for service in &file.service {
            let service_name = format!("{scope}.{}", service.name());
            shape.entries.push(Entry {
                kind: Kind::Service,
                name: service_name.clone(),
                number: 0,
                detail: vec![name.clone()],
            });
            let mut methods = BTreeMap::new();
            for method in &service.method {
                let streaming = match (method.client_streaming(), method.server_streaming()) {
                    (false, false) => "unary",
                    (true, false) => "client-streaming",
                    (false, true) => "server-streaming",
                    (true, true) => "bidi-streaming",
                };
                let entry = Entry {
                    kind: Kind::Rpc,
                    name: format!("{service_name}.{}", method.name()),
                    number: 0,
                    detail: vec![
                        method.input_type().to_owned(),
                        method.output_type().to_owned(),
                        streaming.to_owned(),
                    ],
                };
                shape.entries.push(entry.clone());
                methods.insert(method.name().to_owned(), entry);
            }
            shape.services.insert(service_name, (name.clone(), methods));
        }
    }
    shape
}

/// The lock lines of `package` in `fds`, in declaration order.
pub fn lock_lines(fds: &FileDescriptorSet, package: &str) -> Vec<String> {
    shape_of(fds, package)
        .entries
        .iter()
        .map(Entry::line)
        .collect()
}

/// What [`check_lock`] found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LockReport {
    /// Changes that break the lock: each says what changed and how.
    pub violations: Vec<String>,
    /// Elements the lock does not know yet, as the lines to append.
    pub new_lines: Vec<String>,
}

fn split_member(name: &str) -> (&str, &str) {
    name.rsplit_once('.').expect("a member has an owner")
}

/// Holds `fds` to `lock`: every element the lock records is still there,
/// as it was; or, for a field or an enum value, gone and reserved by
/// number and by name.
pub fn check_lock(lock: &str, fds: &FileDescriptorSet, package: &str) -> LockReport {
    let shape = shape_of(fds, package);
    let mut report = LockReport::default();
    let mut locked = BTreeSet::new();
    for (number, line) in lock.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let entry = match Entry::parse(line) {
            Ok(entry) => entry,
            Err(error) => {
                report
                    .violations
                    .push(format!("line {}: {error}", number + 1));
                continue;
            }
        };
        locked.insert(entry.key());
        if let Some(violation) = check_entry(&entry, &shape) {
            report.violations.push(violation);
        }
    }
    for entry in &shape.entries {
        if !locked.contains(&entry.key()) {
            report.new_lines.push(entry.line());
        }
    }
    report
}

fn check_entry(entry: &Entry, shape: &Shape) -> Option<String> {
    let name = &entry.name;
    match entry.kind {
        Kind::File => (!shape.files.contains(name)).then(|| format!("file {name} was deleted")),
        Kind::Message => match shape.messages.get(name) {
            None => Some(format!("message {} was deleted or renamed", &name[1..])),
            Some(message) if message.file != entry.detail[0] => Some(format!(
                "message {} moved from {} to {}",
                &name[1..],
                entry.detail[0],
                message.file
            )),
            Some(_) => None,
        },
        Kind::Enum => match shape.enums.get(name) {
            None => Some(format!("enum {} was deleted or renamed", &name[1..])),
            Some(enumeration) if enumeration.file != entry.detail[0] => Some(format!(
                "enum {} moved from {} to {}",
                &name[1..],
                entry.detail[0],
                enumeration.file
            )),
            Some(_) => None,
        },
        Kind::Service => match shape.services.get(name) {
            None => Some(format!("service {} was deleted or renamed", &name[1..])),
            Some((file, _)) if *file != entry.detail[0] => Some(format!(
                "service {} moved from {} to {file}",
                &name[1..],
                entry.detail[0]
            )),
            Some(_) => None,
        },
        Kind::Rpc => {
            let (service, method) = split_member(name);
            let current = shape
                .services
                .get(service)
                .and_then(|(_, methods)| methods.get(method));
            match current {
                None => Some(format!("RPC {} was deleted or renamed", &name[1..])),
                Some(current) if current.detail != entry.detail => Some(format!(
                    "RPC {} changed from {} to {}",
                    &name[1..],
                    entry.detail.join(" "),
                    current.detail.join(" ")
                )),
                Some(_) => None,
            }
        }
        Kind::Field => {
            let (owner, field) = split_member(name);
            // A message that is gone is reported as such.
            let message = shape.messages.get(owner)?;
            match message.fields.get(field) {
                Some(current) if current.number != entry.number => Some(format!(
                    "field {} was renumbered from {} to {}",
                    &name[1..],
                    entry.number,
                    current.number
                )),
                Some(current) if current.detail != entry.detail => Some(format!(
                    "field {} changed from `{}` to `{}`",
                    &name[1..],
                    entry.detail.join(" "),
                    current.detail.join(" ")
                )),
                Some(_) => None,
                None => {
                    if let Some(user) = message.numbers.get(&entry.number) {
                        return Some(format!(
                            "field {} was removed and its number {} reused by {user}",
                            &name[1..],
                            entry.number
                        ));
                    }
                    let number_reserved = message
                        .reserved_numbers
                        .iter()
                        .any(|&(start, end)| (start..end).contains(&entry.number));
                    let name_reserved = message.reserved_names.contains(field);
                    (!(number_reserved && name_reserved)).then(|| {
                        format!(
                            "field {} was removed without reserving it: reserve number {} and \
                             name \"{field}\"",
                            &name[1..],
                            entry.number
                        )
                    })
                }
            }
        }
        Kind::Value => {
            let (owner, value) = split_member(name);
            let enumeration = shape.enums.get(owner)?;
            match enumeration.values.get(value) {
                Some(current) if current.number != entry.number => Some(format!(
                    "enum value {} was renumbered from {} to {}",
                    &name[1..],
                    entry.number,
                    current.number
                )),
                Some(_) => None,
                None => {
                    if let Some(user) = enumeration.numbers.get(&entry.number) {
                        return Some(format!(
                            "enum value {} was removed and its number {} reused by {user}",
                            &name[1..],
                            entry.number
                        ));
                    }
                    let number_reserved = enumeration
                        .reserved_numbers
                        .iter()
                        .any(|&(start, end)| (start..=end).contains(&entry.number));
                    let name_reserved = enumeration.reserved_names.contains(value);
                    (!(number_reserved && name_reserved)).then(|| {
                        format!(
                            "enum value {} was removed without reserving it: reserve number {} \
                             and name \"{value}\"",
                            &name[1..],
                            entry.number
                        )
                    })
                }
            }
        }
    }
}
