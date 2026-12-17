//! The mirror checker: holds the schema to the core types, field by
//! field, through serde.
//!
//! [`record`] serializes a core value into a [`Shape`]: its structs with
//! their fields in declaration order, its enums with each variant's
//! declaration index, and its scalars with their Rust types. [`Checker`]
//! walks a shape and the proto message meant to mirror it side by side,
//! and reports, as text, every place where they part:
//!
//! * a core field no proto field mirrors, or a proto field no core field
//!   does;
//! * a field numbered other than by the core's declaration order;
//! * a type, a label or a presence that does not fit the core's: an
//!   `Option` needs `optional` (or a message), a `Vec` needs `repeated`, a
//!   `u64` needs `uint64`, a field that takes a default when left out needs
//!   `optional`, and so on;
//! * an enum value named or numbered other than the core's variant.
//!
//! The naming rules are those of the schema: a proto field is named as the
//! core's, or with `_id` or `_ms` added for an ID or a time, and a plural
//! list of IDs, `gpus`, is `gpu_ids`. What does not follow them is listed
//! in the rule tables below, and the checker reports a rule that nothing
//! used.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use prost_types::field_descriptor_proto::{Label, Type};
use prost_types::{DescriptorProto, EnumDescriptorProto, FieldDescriptorProto, FileDescriptorSet};
use serde::ser::{self, Serialize};

// ---------------------------------------------------------------------
// Recording what serde sees
// ---------------------------------------------------------------------

/// A core value as serde serializes it.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Bool,
    /// A signed integer of so many bits.
    Int(u8),
    /// An unsigned integer of so many bits.
    UInt(u8),
    Float,
    Str(String),
    Bytes,
    None,
    Some(Box<Shape>),
    Unit,
    UnitVariant {
        ty: &'static str,
        index: u32,
        variant: &'static str,
    },
    NewtypeVariant {
        ty: &'static str,
        index: u32,
        variant: &'static str,
        value: Box<Shape>,
    },
    Seq(Vec<Shape>),
    Tuple(Vec<Shape>),
    Map(Vec<(Shape, Shape)>),
    Struct {
        ty: &'static str,
        fields: Vec<(&'static str, Shape)>,
    },
    StructVariant {
        ty: &'static str,
        index: u32,
        variant: &'static str,
        fields: Vec<(&'static str, Shape)>,
    },
}

impl Shape {
    fn kind(&self) -> String {
        match self {
            Self::Bool => "bool".into(),
            Self::Int(bits) => format!("i{bits}"),
            Self::UInt(bits) => format!("u{bits}"),
            Self::Float => "a float".into(),
            Self::Str(_) => "a string".into(),
            Self::Bytes => "bytes".into(),
            Self::None | Self::Some(_) => "an Option".into(),
            Self::Unit => "()".into(),
            Self::UnitVariant { ty, .. } => format!("a {ty} variant"),
            Self::NewtypeVariant { ty, .. } | Self::StructVariant { ty, .. } => {
                format!("a {ty} variant with data")
            }
            Self::Seq(_) => "a list".into(),
            Self::Tuple(_) => "a tuple".into(),
            Self::Map(_) => "a map".into(),
            Self::Struct { ty, .. } => format!("a {ty}"),
        }
    }
}

#[derive(Debug)]
pub struct RecordError(String);

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecordError {}

impl ser::Error for RecordError {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self(message.to_string())
    }
}

/// The shape of `value`.
pub fn record<T: Serialize + ?Sized>(value: &T) -> Shape {
    value
        .serialize(Recorder)
        .expect("every core type serializes")
}

struct Recorder;

pub struct Items {
    tuple: bool,
    items: Vec<Shape>,
}

pub struct Entries {
    entries: Vec<(Shape, Shape)>,
    key: Option<Shape>,
}

pub struct Fields {
    ty: &'static str,
    variant: Option<(u32, &'static str)>,
    fields: Vec<(&'static str, Shape)>,
}

type Done = Result<Shape, RecordError>;

impl ser::Serializer for Recorder {
    type Ok = Shape;
    type Error = RecordError;
    type SerializeSeq = Items;
    type SerializeTuple = Items;
    type SerializeTupleStruct = Items;
    type SerializeTupleVariant = Items;
    type SerializeMap = Entries;
    type SerializeStruct = Fields;
    type SerializeStructVariant = Fields;

    fn serialize_bool(self, _: bool) -> Done {
        Ok(Shape::Bool)
    }
    fn serialize_i8(self, _: i8) -> Done {
        Ok(Shape::Int(8))
    }
    fn serialize_i16(self, _: i16) -> Done {
        Ok(Shape::Int(16))
    }
    fn serialize_i32(self, _: i32) -> Done {
        Ok(Shape::Int(32))
    }
    fn serialize_i64(self, _: i64) -> Done {
        Ok(Shape::Int(64))
    }
    fn serialize_u8(self, _: u8) -> Done {
        Ok(Shape::UInt(8))
    }
    fn serialize_u16(self, _: u16) -> Done {
        Ok(Shape::UInt(16))
    }
    fn serialize_u32(self, _: u32) -> Done {
        Ok(Shape::UInt(32))
    }
    fn serialize_u64(self, _: u64) -> Done {
        Ok(Shape::UInt(64))
    }
    fn serialize_f32(self, _: f32) -> Done {
        Ok(Shape::Float)
    }
    fn serialize_f64(self, _: f64) -> Done {
        Ok(Shape::Float)
    }
    fn serialize_char(self, value: char) -> Done {
        Ok(Shape::Str(value.to_string()))
    }
    fn serialize_str(self, value: &str) -> Done {
        Ok(Shape::Str(value.to_owned()))
    }
    fn serialize_bytes(self, _: &[u8]) -> Done {
        Ok(Shape::Bytes)
    }
    fn serialize_none(self) -> Done {
        Ok(Shape::None)
    }
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Done {
        Ok(Shape::Some(Box::new(record(value))))
    }
    fn serialize_unit(self) -> Done {
        Ok(Shape::Unit)
    }
    fn serialize_unit_struct(self, _: &'static str) -> Done {
        Ok(Shape::Unit)
    }
    fn serialize_unit_variant(self, ty: &'static str, index: u32, variant: &'static str) -> Done {
        Ok(Shape::UnitVariant { ty, index, variant })
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, value: &T) -> Done {
        Ok(record(value))
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        ty: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Done {
        Ok(Shape::NewtypeVariant {
            ty,
            index,
            variant,
            value: Box::new(record(value)),
        })
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Items, RecordError> {
        Ok(Items {
            tuple: false,
            items: Vec::new(),
        })
    }
    fn serialize_tuple(self, _: usize) -> Result<Items, RecordError> {
        Ok(Items {
            tuple: true,
            items: Vec::new(),
        })
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Items, RecordError> {
        self.serialize_tuple(0)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Items, RecordError> {
        self.serialize_tuple(0)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Entries, RecordError> {
        Ok(Entries {
            entries: Vec::new(),
            key: None,
        })
    }
    fn serialize_struct(self, ty: &'static str, _: usize) -> Result<Fields, RecordError> {
        Ok(Fields {
            ty,
            variant: None,
            fields: Vec::new(),
        })
    }
    fn serialize_struct_variant(
        self,
        ty: &'static str,
        index: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Fields, RecordError> {
        Ok(Fields {
            ty,
            variant: Some((index, variant)),
            fields: Vec::new(),
        })
    }
}

impl Items {
    fn push<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        self.items.push(record(value));
        Ok(())
    }
    fn done(self) -> Done {
        Ok(if self.tuple {
            Shape::Tuple(self.items)
        } else {
            Shape::Seq(self.items)
        })
    }
}

impl ser::SerializeSeq for Items {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        self.push(value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

impl ser::SerializeTuple for Items {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        self.push(value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

impl ser::SerializeTupleStruct for Items {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        self.push(value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

impl ser::SerializeTupleVariant for Items {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        self.push(value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

impl ser::SerializeMap for Entries {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), RecordError> {
        self.key = Some(record(key));
        Ok(())
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), RecordError> {
        let key = self.key.take().expect("a key comes before its value");
        self.entries.push((key, record(value)));
        Ok(())
    }
    fn end(self) -> Done {
        Ok(Shape::Map(self.entries))
    }
}

impl Fields {
    fn push<T: Serialize + ?Sized>(
        &mut self,
        name: &'static str,
        value: &T,
    ) -> Result<(), RecordError> {
        self.fields.push((name, record(value)));
        Ok(())
    }
    fn done(self) -> Done {
        Ok(match self.variant {
            None => Shape::Struct {
                ty: self.ty,
                fields: self.fields,
            },
            Some((index, variant)) => Shape::StructVariant {
                ty: self.ty,
                index,
                variant,
                fields: self.fields,
            },
        })
    }
}

impl ser::SerializeStruct for Fields {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        name: &'static str,
        value: &T,
    ) -> Result<(), RecordError> {
        self.push(name, value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

impl ser::SerializeStructVariant for Fields {
    type Ok = Shape;
    type Error = RecordError;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        name: &'static str,
        value: &T,
    ) -> Result<(), RecordError> {
        self.push(name, value)
    }
    fn end(self) -> Done {
        self.done()
    }
}

// ---------------------------------------------------------------------
// The rules that are not the naming rule
// ---------------------------------------------------------------------

/// A core field mirrored by several proto fields, one per element of the
/// tuple it holds.
pub const SPLIT_FIELDS: &[(&str, &str, &[&str])] = &[(
    "SparePolicy",
    "spares_per_gpus",
    &["spares_per", "per_gpus"],
)];

/// Core types every field of which takes a default when left out
/// (`#[serde(default)]`), and single fields that do: on the wire they are
/// `optional`, since zero is often refused and absence is not zero.
pub const DEFAULTED_TYPES: &[&str] = &[
    "FabricParams",
    "FatTreeParams",
    "HgxSuperpodParams",
    "Nvl72SuParams",
    "DualPlaneParams",
];

/// See [`DEFAULTED_TYPES`].
pub const DEFAULTED_FIELDS: &[(&str, &str)] = &[("LinkSpec", "oversubscription_bp")];

/// Enum values not named by the rule: the core's serde name in upper snake
/// case after the enum's prefix.
pub const VALUE_RENAMES: &[(&str, &str, &str)] =
    &[("SwitchRole", "nv-switch", "SWITCH_ROLE_NVSWITCH")];

/// Core enums mirrored by a proto enum of another name.
pub const ENUM_RENAMES: &[(&str, &str)] = &[("GpuModel", "KnownGpuModel")];

/// Variants of internally tagged core enums, by proto message, in the
/// core's declaration order: serde gives their tag, not their index.
pub const TAGGED: &[(&str, &[&str])] = &[
    (
        "GeneratorSpec",
        &["fat_tree", "hgx_superpod", "nvl72_su", "dual_plane"],
    ),
    ("TopologySpec", &["Generated", "Explicit"]),
];

/// Core fields mirrored by a proto field the naming rule does not give.
pub const FIELD_RENAMES: &[(&str, &str, &str)] = &[("DecisionRecord", "scope", "scope_domain_id")];

/// Variants of core enums with data mirrored by a oneof member the naming
/// rule does not give: `(core enum, variant, member)`.
pub const MEMBER_RENAMES: &[(&str, &str, &str)] = &[
    ("IsolationClaim", "ib-partition", "ib_pkey"),
    ("IsolationClaim", "tenant-network", "tenant_vni"),
];

/// Variants that hold one unnamed value and are mirrored by a message of
/// one field, like every other variant of their enum:
/// `(core enum, variant, the field)`.
pub const WRAPPED_VARIANTS: &[(&str, &str, &str)] =
    &[("Notice", "reservation-created", "reservation_id")];

/// Proto messages and enums of the mirrored files that mirror no core
/// type, and why. They are held to the schema's rules, not to the core.
pub const NOT_MIRRORS: &[(&str, &str)] = &[
    ("TopologySummary", "computed by the server from a topology"),
    ("LevelCount", "an entry of TopologySummary"),
    ("GpuModelCount", "an entry of TopologySummary"),
    (
        "WorkloadPhase",
        "the engine's view of a workload; converted in topsched-api",
    ),
    (
        "WorkloadStatus",
        "the engine's view of a workload; converted in topsched-api",
    ),
    (
        "WorkloadView",
        "the engine's view of a workload; converted in topsched-api",
    ),
    (
        "NoticeEvent",
        "the engine's numbering of a notice it sends; built in topsched-api",
    ),
];

// ---------------------------------------------------------------------
// The checker
// ---------------------------------------------------------------------

const PREFIX: &str = ".topsched.v1.";

fn short(name: &str) -> &str {
    name.strip_prefix(PREFIX).unwrap_or(name)
}

fn full(name: &str) -> String {
    format!("{PREFIX}{name}")
}

/// `nvlink-domain` as `NVLINK_DOMAIN`, `NO_NVLINK_DOMAIN_FITS` as itself.
fn upper(variant: &str) -> String {
    variant.replace('-', "_").to_ascii_uppercase()
}

/// `any-of` as `any_of`, `Generated` as `generated`.
fn snake(variant: &str) -> String {
    variant.replace('-', "_").to_ascii_lowercase()
}

fn type_name(field: &FieldDescriptorProto) -> String {
    match field.r#type() {
        Type::Message | Type::Enum => short(field.type_name()).to_owned(),
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

/// Holds the schema to the core. See the [module documentation](self).
pub struct Checker<'a> {
    messages: BTreeMap<String, &'a DescriptorProto>,
    enums: BTreeMap<String, &'a EnumDescriptorProto>,
    files: BTreeMap<String, String>,
    /// Every proto field a core field mirrors: `(message, field)`.
    pub claimed_fields: BTreeSet<(String, String)>,
    /// Every proto enum value a core variant mirrors: `(enum, value)`.
    pub claimed_values: BTreeSet<(String, String)>,
    /// What does not agree, as text.
    pub findings: BTreeSet<String>,
    /// Core struct types checked.
    pub core_types: BTreeSet<String>,
    /// Core fields checked, as `Type.field`.
    pub core_fields: BTreeSet<String>,
    /// Core enum variants checked, as `Type::variant`.
    pub core_variants: BTreeSet<String>,
    used_rules: BTreeSet<String>,
}

impl<'a> Checker<'a> {
    pub fn new(fds: &'a FileDescriptorSet) -> Self {
        fn walk<'a>(
            scope: &str,
            file: &str,
            messages: &'a [DescriptorProto],
            checker: &mut Checker<'a>,
        ) {
            for message in messages {
                let name = format!("{scope}.{}", message.name());
                for nested in &message.enum_type {
                    let enum_name = format!("{name}.{}", nested.name());
                    checker.files.insert(enum_name.clone(), file.to_owned());
                    checker.enums.insert(enum_name, nested);
                }
                walk(&name, file, &message.nested_type, checker);
                checker.files.insert(name.clone(), file.to_owned());
                checker.messages.insert(name, message);
            }
        }
        let mut checker = Self {
            messages: BTreeMap::new(),
            enums: BTreeMap::new(),
            files: BTreeMap::new(),
            claimed_fields: BTreeSet::new(),
            claimed_values: BTreeSet::new(),
            findings: BTreeSet::new(),
            core_types: BTreeSet::new(),
            core_fields: BTreeSet::new(),
            core_variants: BTreeSet::new(),
            used_rules: BTreeSet::new(),
        };
        for file in &fds.file {
            let scope = format!(".{}", file.package());
            for enumeration in &file.enum_type {
                let name = format!("{scope}.{}", enumeration.name());
                checker.files.insert(name.clone(), file.name().to_owned());
                checker.enums.insert(name, enumeration);
            }
            walk(&scope, file.name(), &file.message_type, &mut checker);
        }
        checker
    }

    fn find(&mut self, finding: String) {
        self.findings.insert(finding);
    }

    fn use_rule(&mut self, rule: String) {
        self.used_rules.insert(rule);
    }

    fn claim(&mut self, message: &str, field: &str) {
        self.claimed_fields
            .insert((short(message).to_owned(), field.to_owned()));
    }

    /// Holds the proto message `message`, by its short name, to the core
    /// value `shape`.
    pub fn check(&mut self, shape: &Shape, message: &str) {
        self.message(shape, &full(message));
    }

    /// Holds the proto enum `enumeration`, by its short name, to every
    /// variant of a core unit enum, given in declaration order.
    pub fn check_enum(&mut self, variants: &[Shape], enumeration: &str) {
        let name = full(enumeration);
        for shape in variants {
            match shape {
                Shape::UnitVariant { ty, index, variant } => {
                    self.value(&name, ty, *index, variant);
                }
                other => self.find(format!(
                    "{enumeration}: the core value {} is not a unit variant",
                    other.kind()
                )),
            }
        }
    }

    fn message(&mut self, shape: &Shape, message: &str) {
        let Some(descriptor) = self.messages.get(message).copied() else {
            self.find(format!(
                "no message {} to mirror {}",
                short(message),
                shape.kind()
            ));
            return;
        };
        let real_oneofs = real_oneofs(descriptor);
        match shape {
            Shape::Struct { ty, fields }
                if !real_oneofs.is_empty()
                    && matches!(fields.first(), Some(("kind", Shape::Str(_)))) =>
            {
                let Some(("kind", Shape::Str(tag))) = fields.first() else {
                    unreachable!()
                };
                self.tagged(ty, tag, &fields[1..], message, descriptor);
            }
            Shape::Struct { ty, fields } => self.structure(ty, fields, message, descriptor, 0),
            Shape::Seq(items) => {
                let Some(field) = only_field(descriptor) else {
                    self.find(format!(
                        "{} mirrors a list, and has not exactly one field",
                        short(message)
                    ));
                    return;
                };
                if field.label() != Label::Repeated {
                    self.find(format!(
                        "{}.{} mirrors a list, and is not repeated",
                        short(message),
                        field.name()
                    ));
                }
                self.claim(message, field.name());
                self.number(message, field, 1, "the list");
                self.elements(items, field, message);
            }
            Shape::Map(entries) => {
                let Some(field) = only_field(descriptor) else {
                    self.find(format!(
                        "{} mirrors a map, and has not exactly one field",
                        short(message)
                    ));
                    return;
                };
                self.claim(message, field.name());
                self.number(message, field, 1, "the map");
                self.map_field(entries, field, message);
            }
            Shape::UnitVariant { .. }
            | Shape::NewtypeVariant { .. }
            | Shape::StructVariant { .. } => {
                self.variant(shape, message, descriptor);
            }
            other => self.find(format!(
                "{} is a message, and mirrors {}",
                short(message),
                other.kind()
            )),
        }
    }

    /// A core struct, from its `offset`-th field on, mirrored by `message`
    /// numbered from `offset + 1`.
    fn structure(
        &mut self,
        ty: &str,
        fields: &[(&'static str, Shape)],
        message: &str,
        descriptor: &DescriptorProto,
        offset: i32,
    ) {
        self.core_types.insert(ty.to_owned());
        let mut mine: BTreeSet<String> = BTreeSet::new();
        let mut position = offset;
        for (name, shape) in fields {
            self.core_fields.insert(format!("{ty}.{name}"));
            // A field split across several.
            if let Some((_, _, targets)) = SPLIT_FIELDS
                .iter()
                .find(|(rule_ty, rule_field, _)| *rule_ty == ty && rule_field == name)
            {
                self.use_rule(format!("split {ty}.{name}"));
                let items = match shape {
                    Shape::Some(inner) => match inner.as_ref() {
                        Shape::Tuple(items) => items.clone(),
                        other => {
                            self.find(format!("{ty}.{name} holds {}, not a tuple", other.kind()));
                            continue;
                        }
                    },
                    _ => {
                        self.find(format!("{ty}.{name} is None: populate it"));
                        continue;
                    }
                };
                for (target, item) in targets.iter().zip(items) {
                    position += 1;
                    let Some(field) = descriptor.field.iter().find(|f| f.name() == *target) else {
                        self.find(format!(
                            "{}: no field {target} mirrors part of {ty}.{name}",
                            short(message)
                        ));
                        continue;
                    };
                    self.claim(message, target);
                    mine.insert((*target).to_owned());
                    self.number(message, field, position, &format!("{ty}.{name}"));
                    if !field.proto3_optional() {
                        self.find(format!(
                            "{}.{target}: {ty}.{name} is an Option, so it needs `optional`",
                            short(message)
                        ));
                    }
                    self.scalar_or_message(&item, field, message);
                }
                continue;
            }
            // The quota, as entries per model.
            if ty == "Queue" && *name == "quota" {
                position += 1;
                self.use_rule("quota Queue.quota".to_owned());
                if let Some(field) = descriptor.field.iter().find(|f| f.name() == "quota") {
                    self.claim(message, "quota");
                    mine.insert("quota".into());
                    self.number(message, field, position, "Queue.quota");
                    self.quota(shape, field);
                } else {
                    self.find(format!("{}: no field mirrors Queue.quota", short(message)));
                }
                continue;
            }
            position += 1;
            // The field's own name; with `_id`, or `_ms` for a time; and
            // a plural list of IDs, such as `gpus`, as `gpu_ids`.
            let mut candidates = vec![
                (*name).to_owned(),
                format!("{name}_id"),
                format!("{name}_ms"),
            ];
            if let Some(singular) = name.strip_suffix('s') {
                candidates.push(format!("{singular}_ids"));
            }
            if let Some((_, _, renamed)) = FIELD_RENAMES
                .iter()
                .find(|(rule_ty, rule_field, _)| *rule_ty == ty && rule_field == name)
            {
                self.use_rule(format!("field {ty}.{name}"));
                candidates = vec![(*renamed).to_owned()];
            }
            let found: Vec<&FieldDescriptorProto> = descriptor
                .field
                .iter()
                .filter(|field| candidates.iter().any(|c| c == field.name()))
                .collect();
            let field = match found.as_slice() {
                [field] => *field,
                [] => {
                    self.find(format!("{}: no field mirrors {ty}.{name}", short(message)));
                    continue;
                }
                many => {
                    let names: Vec<&str> = many.iter().map(|f| f.name()).collect();
                    self.find(format!(
                        "{}: {} all could mirror {ty}.{name}",
                        short(message),
                        names.join(", ")
                    ));
                    continue;
                }
            };
            self.claim(message, field.name());
            mine.insert(field.name().to_owned());
            self.number(message, field, position, &format!("{ty}.{name}"));
            let defaulted =
                DEFAULTED_TYPES.contains(&ty) || DEFAULTED_FIELDS.contains(&(ty, *name));
            if DEFAULTED_TYPES.contains(&ty) {
                self.use_rule(format!("defaulted {ty}"));
            }
            if DEFAULTED_FIELDS.contains(&(ty, *name)) {
                self.use_rule(format!("defaulted {ty}.{name}"));
            }
            self.field(shape, field, message, defaulted, &format!("{ty}.{name}"));
        }
        for field in &descriptor.field {
            if !mine.contains(field.name()) && field.number() > offset {
                self.find(format!(
                    "{}.{}: no field of {ty} mirrors it",
                    short(message),
                    field.name()
                ));
            }
        }
    }

    fn number(&mut self, message: &str, field: &FieldDescriptorProto, position: i32, what: &str) {
        if field.number() != position {
            self.find(format!(
                "{}.{} is number {}; {what} is the core's field {position}, so it is number \
                 {position}",
                short(message),
                field.name(),
                field.number()
            ));
        }
    }

    /// A core field's value, with its Option or list, at `field`.
    fn field(
        &mut self,
        shape: &Shape,
        field: &FieldDescriptorProto,
        message: &str,
        defaulted: bool,
        core: &str,
    ) {
        let at = format!("{}.{}", short(message), field.name());
        let repeated = field.label() == Label::Repeated;
        let has_message = field.r#type() == Type::Message;
        match shape {
            Shape::Some(inner) => {
                if repeated {
                    self.find(format!("{at} is repeated; {core} is an Option"));
                } else if !has_message && !field.proto3_optional() {
                    self.find(format!("{at}: {core} is an Option, so it needs `optional`"));
                }
                self.scalar_or_message(inner, field, message);
            }
            Shape::None => self.find(format!("{core} is None: populate it so {at} is checked")),
            Shape::Seq(items) if repeated => self.elements(items, field, message),
            Shape::Map(entries) if repeated => self.map_field(entries, field, message),
            other => {
                if repeated {
                    self.find(format!("{at} is repeated; {core} is {}", other.kind()));
                }
                if !has_message && field.proto3_optional() && !defaulted {
                    self.find(format!(
                        "{at} is `optional`; {core} is neither an Option nor defaulted"
                    ));
                }
                if !has_message && !field.proto3_optional() && defaulted {
                    self.find(format!(
                        "{at}: {core} takes a default when left out, so it needs `optional`"
                    ));
                }
                self.scalar_or_message(other, field, message);
            }
        }
    }

    fn elements(&mut self, items: &[Shape], field: &FieldDescriptorProto, message: &str) {
        if items.is_empty() {
            self.find(format!(
                "{}.{}: the core's list is empty; populate it",
                short(message),
                field.name()
            ));
        }
        for item in items {
            self.scalar_or_message(item, field, message);
        }
    }

    /// A core map as a repeated field of entries: key first, then the
    /// value, or the value's fields.
    fn map_field(
        &mut self,
        entries: &[(Shape, Shape)],
        field: &FieldDescriptorProto,
        message: &str,
    ) {
        let at = format!("{}.{}", short(message), field.name());
        if field.label() != Label::Repeated || field.r#type() != Type::Message {
            self.find(format!("{at} mirrors a map, and is not a repeated message"));
            return;
        }
        if entries.is_empty() {
            self.find(format!("{at}: the core's map is empty; populate it"));
        }
        let entry_name = field.type_name().to_owned();
        let Some(entry) = self.messages.get(&entry_name).copied() else {
            return;
        };
        let Some(key) = entry.field.iter().find(|f| f.number() == 1) else {
            self.find(format!(
                "{}: an entry has no key at number 1",
                short(&entry_name)
            ));
            return;
        };
        for (key_shape, value) in entries {
            self.claim(&entry_name, key.name());
            self.scalar_or_message(key_shape, key, &entry_name);
            match value {
                Shape::Struct { ty, fields } => self.structure(ty, fields, &entry_name, entry, 1),
                other => match entry.field.iter().find(|f| f.number() == 2) {
                    Some(value_field) => {
                        self.claim(&entry_name, value_field.name());
                        self.scalar_or_message(other, value_field, &entry_name);
                        if entry.field.len() != 2 {
                            self.find(format!(
                                "{}: an entry of a map of values has a key and a value only",
                                short(&entry_name)
                            ));
                        }
                    }
                    None => self.find(format!("{}: no value at number 2", short(&entry_name))),
                },
            }
        }
    }

    /// One value, past its Option or list, at `field`.
    fn scalar_or_message(&mut self, shape: &Shape, field: &FieldDescriptorProto, message: &str) {
        let at = format!("{}.{}", short(message), field.name());
        let kind = field.r#type();
        let fits = match shape {
            Shape::Bool => kind == Type::Bool,
            Shape::Int(8 | 16 | 32) => kind == Type::Int32,
            Shape::Int(_) => kind == Type::Int64,
            Shape::UInt(8 | 16 | 32) => kind == Type::Uint32,
            Shape::UInt(_) => kind == Type::Uint64,
            Shape::Str(_) => kind == Type::String,
            Shape::Bytes => kind == Type::Bytes,
            Shape::UnitVariant { ty, index, variant } if kind == Type::Enum => {
                let enumeration = field.type_name().to_owned();
                self.value(&enumeration, ty, *index, variant);
                true
            }
            Shape::UnitVariant { .. }
            | Shape::NewtypeVariant { .. }
            | Shape::StructVariant { .. }
            | Shape::Struct { .. }
            | Shape::Seq(_)
            | Shape::Map(_)
                if kind == Type::Message =>
            {
                let nested = field.type_name().to_owned();
                self.message(shape, &nested);
                true
            }
            _ => false,
        };
        if !fits {
            self.find(format!(
                "{at} is {}; the core's value is {}",
                type_name(field),
                shape.kind()
            ));
        }
    }

    /// One core unit variant, mirrored by a value of `enumeration`.
    fn value(&mut self, enumeration: &str, ty: &str, index: u32, variant: &str) {
        self.core_variants.insert(format!("{ty}::{variant}"));
        let Some(descriptor) = self.enums.get(enumeration).copied() else {
            self.find(format!("no enum {} mirrors {ty}", short(enumeration)));
            return;
        };
        let expected_enum = ENUM_RENAMES
            .iter()
            .find(|(core, _)| *core == ty)
            .map_or(ty, |(_, proto)| *proto);
        if expected_enum != ty {
            self.use_rule(format!("enum {ty}"));
        }
        if short(enumeration) != expected_enum {
            self.find(format!(
                "{} mirrors {ty}, which the schema calls {expected_enum}",
                short(enumeration)
            ));
        }
        let prefix = super::schema::upper_snake(descriptor.name());
        let expected = match VALUE_RENAMES
            .iter()
            .find(|(core, core_variant, _)| *core == ty && *core_variant == variant)
        {
            Some((_, _, renamed)) => {
                self.use_rule(format!("value {ty}::{variant}"));
                (*renamed).to_owned()
            }
            None => format!("{prefix}_{}", upper(variant)),
        };
        match descriptor
            .value
            .iter()
            .find(|value| value.name() == expected)
        {
            None => self.find(format!(
                "{} has no value {expected} for {ty}::{variant}",
                short(enumeration)
            )),
            Some(value) => {
                let number = i32::try_from(index).unwrap() + 1;
                if value.number() != number {
                    self.find(format!(
                        "{}.{expected} is number {}; {ty}::{variant} is the core's variant \
                         {number}",
                        short(enumeration),
                        value.number()
                    ));
                }
                self.claimed_values
                    .insert((short(enumeration).to_owned(), expected));
            }
        }
    }

    /// One variant of a core enum with data, mirrored by a member of the
    /// oneof of `message`.
    fn variant(&mut self, shape: &Shape, message: &str, descriptor: &DescriptorProto) {
        let (ty, index, variant) = match shape {
            Shape::UnitVariant { ty, index, variant }
            | Shape::NewtypeVariant {
                ty, index, variant, ..
            }
            | Shape::StructVariant {
                ty, index, variant, ..
            } => (*ty, *index, *variant),
            _ => unreachable!("called for variants"),
        };
        self.core_variants.insert(format!("{ty}::{variant}"));
        let oneofs = real_oneofs(descriptor);
        if oneofs.len() != 1 {
            self.find(format!(
                "{} mirrors the enum {ty}, and has {} oneofs, not one",
                short(message),
                oneofs.len()
            ));
            return;
        }
        let members: Vec<&FieldDescriptorProto> = descriptor
            .field
            .iter()
            .filter(|field| field.oneof_index == Some(oneofs[0]) && !field.proto3_optional())
            .collect();

        // GpuModel: the named variants are values of one enum member.
        if ty == "GpuModel" {
            self.use_rule("enum GpuModel".to_owned());
            if let Shape::UnitVariant { .. } = shape {
                let Some(known) = members.iter().find(|m| m.name() == "known") else {
                    self.find(format!("{}: no member `known`", short(message)));
                    return;
                };
                self.claim(message, "known");
                if known.number() != 1 {
                    self.find(format!(
                        "{}.known is number {}, not 1",
                        short(message),
                        known.number()
                    ));
                }
                let enumeration = known.type_name().to_owned();
                self.value(&enumeration, ty, index, variant);
                return;
            }
            if let Shape::NewtypeVariant { value, .. } = shape {
                let Some(other) = members.iter().find(|m| m.name() == "other") else {
                    self.find(format!("{}: no member `other`", short(message)));
                    return;
                };
                self.claim(message, "other");
                if other.number() != 2 {
                    self.find(format!(
                        "{}.other is number {}, not 2",
                        short(message),
                        other.number()
                    ));
                }
                self.scalar_or_message(value, other, message);
                return;
            }
        }

        let base = snake(variant);
        let mut candidates = vec![base.clone(), format!("{base}_id")];
        if let Shape::StructVariant { fields, .. } = shape {
            if let [(only, _)] = fields.as_slice() {
                candidates.push(format!("{base}_{only}"));
            }
        }
        if let Some((_, _, renamed)) = MEMBER_RENAMES
            .iter()
            .find(|(rule_ty, rule_variant, _)| *rule_ty == ty && *rule_variant == variant)
        {
            self.use_rule(format!("member {ty}::{variant}"));
            candidates = vec![(*renamed).to_owned()];
        }
        let found: Vec<&&FieldDescriptorProto> = members
            .iter()
            .filter(|member| candidates.iter().any(|c| c == member.name()))
            .collect();
        let member = match found.as_slice() {
            [member] => **member,
            [] => {
                self.find(format!(
                    "{}: no member of the oneof mirrors {ty}::{variant}",
                    short(message)
                ));
                return;
            }
            _ => {
                self.find(format!(
                    "{}: several members could mirror {ty}::{variant}",
                    short(message)
                ));
                return;
            }
        };
        self.claim(message, member.name());
        let number = i32::try_from(index).unwrap() + 1;
        if member.number() != number {
            self.find(format!(
                "{}.{} is number {}; {ty}::{variant} is the core's variant {number}",
                short(message),
                member.name(),
                member.number()
            ));
        }
        match shape {
            Shape::UnitVariant { .. } => {
                // An empty message: the variant carries nothing.
                let empty = member.r#type() == Type::Message
                    && self
                        .messages
                        .get(member.type_name())
                        .is_some_and(|nested| nested.field.is_empty());
                if !empty {
                    self.find(format!(
                        "{}.{}: {ty}::{variant} carries nothing, so it is an empty message",
                        short(message),
                        member.name()
                    ));
                }
            }
            Shape::NewtypeVariant { value, .. } => {
                let wrapped = WRAPPED_VARIANTS
                    .iter()
                    .find(|(rule_ty, rule_variant, _)| *rule_ty == ty && *rule_variant == variant);
                let Some((_, _, inner)) = wrapped else {
                    self.scalar_or_message(value, member, message);
                    return;
                };
                self.use_rule(format!("wrapped {ty}::{variant}"));
                let nested_name = member.type_name().to_owned();
                let nested = (member.r#type() == Type::Message)
                    .then(|| self.messages.get(&nested_name).copied())
                    .flatten();
                let Some(nested) = nested else {
                    self.find(format!(
                        "{}.{} mirrors {ty}::{variant} as a message of one field, and is not \
                         a message",
                        short(message),
                        member.name()
                    ));
                    return;
                };
                match nested.field.as_slice() {
                    [field] if field.name() == *inner => {
                        self.claim(&nested_name, field.name());
                        self.number(&nested_name, field, 1, &format!("{ty}::{variant}"));
                        if field.label() == Label::Repeated || field.proto3_optional() {
                            self.find(format!(
                                "{}.{inner} holds the one value of {ty}::{variant}: neither \
                                 repeated nor `optional`",
                                short(&nested_name)
                            ));
                        }
                        self.scalar_or_message(value, field, &nested_name);
                    }
                    _ => self.find(format!(
                        "{} mirrors {ty}::{variant}: it has the one field {inner}",
                        short(&nested_name)
                    )),
                }
            }
            Shape::StructVariant { fields, .. } => {
                if let ([(_, only)], true) = (
                    fields.as_slice(),
                    member.name() != base && member.r#type() != Type::Message,
                ) {
                    self.scalar_or_message(only, member, message);
                } else if member.r#type() == Type::Message {
                    let nested_name = member.type_name().to_owned();
                    if let Some(nested) = self.messages.get(&nested_name).copied() {
                        self.structure(
                            &format!("{ty}::{variant}"),
                            fields,
                            &nested_name,
                            nested,
                            0,
                        );
                    }
                } else {
                    self.find(format!(
                        "{}.{} mirrors {ty}::{variant}, which has fields, and is not a message",
                        short(message),
                        member.name()
                    ));
                }
            }
            _ => unreachable!(),
        }
    }

    /// A variant of an internally tagged core enum: its tag, then its
    /// fields, which a member's message mirrors.
    fn tagged(
        &mut self,
        ty: &str,
        tag: &str,
        rest: &[(&'static str, Shape)],
        message: &str,
        descriptor: &DescriptorProto,
    ) {
        let enum_name = short(message).to_owned();
        self.core_variants.insert(format!("{enum_name}::{tag}"));
        let Some((_, order)) = TAGGED.iter().find(|(name, _)| *name == enum_name) else {
            self.find(format!(
                "{enum_name}: a tagged enum with no variant order in TAGGED"
            ));
            return;
        };
        self.use_rule(format!("tagged {enum_name}"));
        let Some(index) = order.iter().position(|variant| *variant == tag) else {
            self.find(format!("{enum_name}: the tag {tag} is not in TAGGED"));
            return;
        };
        let name = snake(tag);
        let Some(member) = descriptor.field.iter().find(|field| field.name() == name) else {
            self.find(format!(
                "{enum_name}: no member of the oneof mirrors {enum_name}::{tag}"
            ));
            return;
        };
        self.claim(message, member.name());
        let number = i32::try_from(index).unwrap() + 1;
        if member.number() != number {
            self.find(format!(
                "{enum_name}.{name} is number {}; {enum_name}::{tag} is the core's variant {number}",
                member.number()
            ));
        }
        let nested_name = member.type_name().to_owned();
        let Some(nested) = self.messages.get(&nested_name).copied() else {
            self.find(format!("{enum_name}.{name} is not a message"));
            return;
        };
        let all_named = rest
            .iter()
            .all(|(field, _)| nested.field.iter().any(|f| f.name() == *field));
        match rest {
            [(_, only)] if !all_named => self.message(only, &nested_name),
            _ => {
                let core = if ty == enum_name {
                    format!("{ty}::{tag}")
                } else {
                    ty.to_owned()
                };
                self.structure(&core, rest, &nested_name, nested, 0);
            }
        }
    }

    /// The core's quota, two maps by model, as one entry per model.
    fn quota(&mut self, shape: &Shape, field: &FieldDescriptorProto) {
        let entry_name = field.type_name().to_owned();
        let Some(entry) = self.messages.get(&entry_name).copied() else {
            return;
        };
        let Shape::Struct { fields, .. } = shape else {
            self.find(format!(
                "Queue.quota mirrors {}, not the quota",
                shape.kind()
            ));
            return;
        };
        if field.label() != Label::Repeated {
            self.find("Queue.quota is not repeated".to_owned());
        }
        // The model first, then each of the core's maps in its order.
        let expected: Vec<(&str, i32)> = std::iter::once(("model", 1))
            .chain(
                fields
                    .iter()
                    .zip(2..)
                    .map(|((name, _), number)| (*name, number)),
            )
            .collect();
        for (name, number) in &expected {
            match entry.field.iter().find(|f| f.name() == *name) {
                Some(found) => {
                    self.claim(&entry_name, name);
                    if found.number() != *number {
                        self.find(format!(
                            "{}.{name} is number {}, not {number}",
                            short(&entry_name),
                            found.number()
                        ));
                    }
                    if *name != "model" && found.r#type() != Type::Uint32 {
                        self.find(format!("{}.{name} is not uint32", short(&entry_name)));
                    }
                }
                None => self.find(format!("{}: no field {name}", short(&entry_name))),
            }
        }
        if entry.field.len() != expected.len() {
            self.find(format!(
                "{} has {} fields; the quota gives it {}",
                short(&entry_name),
                entry.field.len(),
                expected.len()
            ));
        }
        for (name, map) in fields {
            self.core_fields.insert(format!("Quota.{name}"));
            let Shape::Seq(entries) = map else { continue };
            if entries.is_empty() {
                self.find(format!("Quota.{name} is empty; populate it"));
            }
            for quota_entry in entries {
                let Shape::Struct { fields, .. } = quota_entry else {
                    continue;
                };
                if let Some((_, model)) = fields.iter().find(|(n, _)| *n == "model") {
                    if let Some(model_field) = entry.field.iter().find(|f| f.name() == "model") {
                        self.scalar_or_message(model, model_field, &entry_name);
                    }
                }
            }
        }
    }

    /// Every rule of the tables above that nothing used.
    pub fn unused_rules(&self) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        all.extend(
            SPLIT_FIELDS
                .iter()
                .map(|(ty, field, _)| format!("split {ty}.{field}")),
        );
        all.extend(DEFAULTED_TYPES.iter().map(|ty| format!("defaulted {ty}")));
        all.extend(
            DEFAULTED_FIELDS
                .iter()
                .map(|(ty, field)| format!("defaulted {ty}.{field}")),
        );
        all.extend(
            VALUE_RENAMES
                .iter()
                .map(|(ty, variant, _)| format!("value {ty}::{variant}")),
        );
        all.extend(ENUM_RENAMES.iter().map(|(ty, _)| format!("enum {ty}")));
        all.extend(
            FIELD_RENAMES
                .iter()
                .map(|(ty, field, _)| format!("field {ty}.{field}")),
        );
        all.extend(
            MEMBER_RENAMES
                .iter()
                .map(|(ty, variant, _)| format!("member {ty}::{variant}")),
        );
        all.extend(
            WRAPPED_VARIANTS
                .iter()
                .map(|(ty, variant, _)| format!("wrapped {ty}::{variant}")),
        );
        all.extend(TAGGED.iter().map(|(ty, _)| format!("tagged {ty}")));
        all.push("quota Queue.quota".to_owned());
        all.into_iter()
            .filter(|rule| !self.used_rules.contains(rule))
            .collect()
    }

    /// Every field and enum value of the messages and enums of `files`
    /// that no core field or variant mirrors, leaving out
    /// [`NOT_MIRRORS`] and the `_UNSPECIFIED` values; and every entry of
    /// [`NOT_MIRRORS`] that is not there or is mirrored after all.
    pub fn unaccounted(&self, files: &[&str]) -> Vec<String> {
        let mut found = Vec::new();
        let not_mirrors: BTreeSet<String> =
            NOT_MIRRORS.iter().map(|(name, _)| full(name)).collect();
        let in_files = |name: &str| {
            self.files
                .get(name)
                .is_some_and(|f| files.contains(&f.as_str()))
        };
        for (name, message) in &self.messages {
            if !in_files(name) || not_mirrors.contains(name) {
                continue;
            }
            for field in &message.field {
                let key = (short(name).to_owned(), field.name().to_owned());
                if !self.claimed_fields.contains(&key) {
                    found.push(format!("{}.{} mirrors nothing", key.0, key.1));
                }
            }
        }
        for (name, enumeration) in &self.enums {
            if !in_files(name) || not_mirrors.contains(name) {
                continue;
            }
            for value in &enumeration.value {
                if value.number() == 0 {
                    continue;
                }
                let key = (short(name).to_owned(), value.name().to_owned());
                if !self.claimed_values.contains(&key) {
                    found.push(format!("{}.{} mirrors nothing", key.0, key.1));
                }
            }
        }
        for (name, _) in NOT_MIRRORS {
            let qualified = full(name);
            let exists =
                self.messages.contains_key(&qualified) || self.enums.contains_key(&qualified);
            if !exists {
                found.push(format!(
                    "NOT_MIRRORS lists {name}, which is not in the schema"
                ));
            }
            let mirrored = self.claimed_fields.iter().any(|(m, _)| m == name)
                || self.claimed_values.iter().any(|(e, _)| e == name);
            if mirrored {
                found.push(format!(
                    "NOT_MIRRORS lists {name}, and a core type mirrors it"
                ));
            }
        }
        found
    }

    /// How many fields and enum values of `files` there are, leaving out
    /// the `_UNSPECIFIED` values.
    pub fn element_counts(&self, files: &[&str]) -> (usize, usize) {
        let in_files = |name: &str| {
            self.files
                .get(name)
                .is_some_and(|f| files.contains(&f.as_str()))
        };
        let fields = self
            .messages
            .iter()
            .filter(|(name, _)| in_files(name))
            .map(|(_, message)| message.field.len())
            .sum();
        let values = self
            .enums
            .iter()
            .filter(|(name, _)| in_files(name))
            .map(|(_, enumeration)| enumeration.value.iter().filter(|v| v.number() != 0).count())
            .sum();
        (fields, values)
    }
}

fn real_oneofs(descriptor: &DescriptorProto) -> Vec<i32> {
    (0..descriptor.oneof_decl.len() as i32)
        .filter(|index| {
            !descriptor
                .field
                .iter()
                .any(|field| field.oneof_index == Some(*index) && field.proto3_optional())
        })
        .collect()
}

fn only_field(descriptor: &DescriptorProto) -> Option<&FieldDescriptorProto> {
    match descriptor.field.as_slice() {
        [field] => Some(field),
        _ => None,
    }
}
