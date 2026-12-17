//! Messages by their descriptor: for the conversion tests to see which
//! fields a value sets, and to break a message one field at a time by
//! the field's own path, `role_sets[1].shape.tp`, with no code written
//! for the message.

#![allow(dead_code)]

use prost::Message;
use prost_reflect::{
    DescriptorPool, DynamicMessage, FieldDescriptor, Kind, MessageDescriptor, ReflectMessage, Value,
};

const PREFIX: &str = "topsched.v1.";

/// The schema the crate ships.
pub fn pool() -> DescriptorPool {
    DescriptorPool::decode(topsched_proto::FILE_DESCRIPTOR_SET).expect("the descriptor decodes")
}

/// The message `ty` of the API, by its name in the schema:
/// `Signal.FabricReady` for a nested one.
pub fn descriptor(pool: &DescriptorPool, ty: &str) -> MessageDescriptor {
    pool.get_message_by_name(&format!("{PREFIX}{ty}"))
        .unwrap_or_else(|| panic!("the schema has no message {ty}"))
}

/// `bytes` as a message of `ty`.
pub fn dynamic(pool: &DescriptorPool, ty: &str, bytes: &[u8]) -> DynamicMessage {
    DynamicMessage::decode(descriptor(pool, ty), bytes)
        .unwrap_or_else(|error| panic!("not a {ty}: {error}"))
}

/// A name of the schema without its package.
pub fn short(full_name: &str) -> &str {
    full_name.strip_prefix(PREFIX).unwrap_or(full_name)
}

/// The leading comment of a field, on one line.
pub fn comment(field: &FieldDescriptor) -> String {
    field
        .parent_file()
        .file_descriptor_proto()
        .source_code_info
        .iter()
        .flat_map(|info| info.location.iter())
        .find(|location| location.path == field.path())
        .and_then(|location| location.leading_comments.clone())
        .unwrap_or_default()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------
// Walking a message
// ---------------------------------------------------------------------

/// One thing a message holds, with the path the conversions would name
/// it by.
#[derive(Clone, Debug)]
pub enum Leaf {
    /// A field that is set: a scalar, an enum, a message or a list, or
    /// one element of a list.
    Field {
        path: String,
        field: FieldDescriptor,
        /// Whether this is an element of a list, not a field itself.
        element: bool,
    },
    /// A oneof of a message that is there, set or not: `path` is the
    /// message's own, empty for the message walked.
    Oneof {
        path: String,
        message: String,
        name: String,
    },
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Everything `message` holds, at any depth, in the order of the
/// schema.
pub fn leaves(message: &DynamicMessage) -> Vec<Leaf> {
    fn walk(message: &DynamicMessage, prefix: &str, out: &mut Vec<Leaf>) {
        let descriptor = message.descriptor();
        for oneof in descriptor.oneofs().filter(|oneof| !oneof.is_synthetic()) {
            out.push(Leaf::Oneof {
                path: prefix.to_owned(),
                message: short(descriptor.full_name()).to_owned(),
                name: oneof.name().to_owned(),
            });
        }
        for (field, value) in message.fields() {
            let path = join(prefix, field.name());
            out.push(Leaf::Field {
                path: path.clone(),
                field: field.clone(),
                element: false,
            });
            match value {
                Value::Message(inner) => walk(inner, &path, out),
                Value::List(items) => {
                    for (index, item) in items.iter().enumerate() {
                        let path = format!("{path}[{index}]");
                        out.push(Leaf::Field {
                            path: path.clone(),
                            field: field.clone(),
                            element: true,
                        });
                        if let Value::Message(inner) = item {
                            walk(inner, &path, out);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(message, "", &mut out);
    out
}

// ---------------------------------------------------------------------
// Changing a message, by path
// ---------------------------------------------------------------------

/// `name[3]` as its name and its index.
fn segment(segment: &str) -> (&str, Option<usize>) {
    match segment.split_once('[') {
        Some((name, index)) => (
            name,
            Some(
                index
                    .trim_end_matches(']')
                    .parse()
                    .unwrap_or_else(|_| panic!("a bad index in {segment}")),
            ),
        ),
        None => (segment, None),
    }
}

/// The value at `path`, to change. A message on the way that is not set
/// is put there, empty.
pub fn at<'a>(message: &'a mut DynamicMessage, path: &str) -> &'a mut Value {
    let (first, rest) = path.split_once('.').map_or((path, ""), |(a, b)| (a, b));
    let (name, index) = segment(first);
    let mut value = message
        .get_field_by_name_mut(name)
        .unwrap_or_else(|| panic!("no field {name}"));
    if let Some(index) = index {
        value = value
            .as_list_mut()
            .unwrap_or_else(|| panic!("{name} is not a list"))
            .get_mut(index)
            .unwrap_or_else(|| panic!("{name} has no entry {index}"));
    }
    if rest.is_empty() {
        return value;
    }
    let inner = value
        .as_message_mut()
        .unwrap_or_else(|| panic!("{first} is not a message"));
    at(inner, rest)
}

/// The message that holds the last field of `path`, and that field's
/// name.
fn holder<'a, 'p>(
    message: &'a mut DynamicMessage,
    path: &'p str,
) -> (&'a mut DynamicMessage, &'p str) {
    match path.rsplit_once('.') {
        None => (message, path),
        Some((parent, last)) => (
            at(message, parent)
                .as_message_mut()
                .unwrap_or_else(|| panic!("{parent} is not a message")),
            last,
        ),
    }
}

/// One change to a message.
#[derive(Clone, Debug)]
pub enum Edit {
    /// The field, or the list element, takes this value. Setting a
    /// member of a oneof unsets the others.
    Set(Value),
    /// The field is unset.
    Clear,
    /// Two entries of the list change places.
    Swap(usize, usize),
    /// The entry of the list is there twice, one after the other.
    Repeat(usize),
    /// The list ends with this, too.
    Push(Value),
    /// The list is empty.
    Empty,
}

/// `message` with `edit` made at `path`.
pub fn edit(message: &mut DynamicMessage, path: &str, edit: Edit) {
    match edit {
        Edit::Set(value) => {
            let (holder, last) = holder(message, path);
            match segment(last) {
                (name, Some(_)) => {
                    let _ = name;
                    *at(holder, last) = value;
                }
                (name, None) => {
                    assert!(
                        holder.descriptor().get_field_by_name(name).is_some(),
                        "no field {path}"
                    );
                    holder
                        .try_set_field_by_name(name, value)
                        .unwrap_or_else(|error| panic!("{path}: {error}"));
                }
            }
        }
        Edit::Clear => {
            let (holder, last) = holder(message, path);
            assert!(
                holder.descriptor().get_field_by_name(last).is_some(),
                "no field {path}"
            );
            holder.clear_field_by_name(last);
        }
        Edit::Swap(a, b) => list(message, path).swap(a, b),
        Edit::Repeat(index) => {
            let items = list(message, path);
            let copy = items[index].clone();
            items.insert(index + 1, copy);
        }
        Edit::Push(value) => list(message, path).push(value),
        Edit::Empty => list(message, path).clear(),
    }
}

fn list<'a>(message: &'a mut DynamicMessage, path: &str) -> &'a mut Vec<Value> {
    at(message, path)
        .as_list_mut()
        .unwrap_or_else(|| panic!("{path} is not a list"))
}

/// The bytes of a message of `ty` with `edits` made, in order.
pub fn edited(pool: &DescriptorPool, ty: &str, bytes: &[u8], edits: &[(&str, Edit)]) -> Vec<u8> {
    let mut message = dynamic(pool, ty, bytes);
    for (path, change) in edits {
        edit(&mut message, path, change.clone());
    }
    message.encode_to_vec()
}

/// Whether a field is an enum, and if so which.
pub fn enum_of(field: &FieldDescriptor) -> Option<prost_reflect::EnumDescriptor> {
    match field.kind() {
        Kind::Enum(enumeration) => Some(enumeration),
        _ => None,
    }
}

/// Whether a field holds a message, and if so which.
pub fn message_of(field: &FieldDescriptor) -> Option<MessageDescriptor> {
    match field.kind() {
        Kind::Message(message) => Some(message),
        _ => None,
    }
}
