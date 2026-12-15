//! How typed values become the bytes the store holds, and back.
//!
//! # The envelope
//!
//! Every stored value is an [`Envelope`]:
//!
//! ```text
//! byte 0       the format: 1 = JSON, 2 = postcard
//! bytes 1..3   the schema version, big-endian
//! bytes 3..    the payload, in that format
//! ```
//!
//! The format byte lets a store hold values written in either format,
//! and be moved from one to the other without a stop. The schema
//! version says which shape of the type the payload has, so that a
//! reader can tell an old value from a new one before it reads it.
//! Version zero is not a version: a value that claims it is refused.
//!
//! # The codecs
//!
//! A [`Codec`] writes and reads enveloped values. [`JsonCodec`] and
//! [`PostcardCodec`] each hold to one format and refuse the other.
//! [`AnyCodec`] reads both, by the format byte, and writes the one it
//! was configured with.
//!
//! Both formats are deterministic: one value has one encoding, as long
//! as the type's own serialization is, which holds for everything in
//! the model, whose collections are ordered.
//!
//! # Which format
//!
//! JSON is the default. It names its fields, so it can be read by eye
//! and survives a field being added. Postcard is several times smaller
//! and faster, but it writes fields by position and nothing else:
//!
//! * a type must keep its fields, and the variants of its enums, in
//!   the order they were written in, and a change of shape needs a new
//!   schema version;
//! * a type whose serialization depends on the format describing itself
//!   cannot be read back. That is so for internally tagged enums
//!   (`#[serde(tag = ...)]`), untagged enums, flattened fields and
//!   fields that are skipped when empty. The topology's specs are such
//!   types and must be stored as JSON.

use core::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::{Result, StoreError};

/// The first schema version, of every stored type.
pub const SCHEMA_V1: u16 = 1;

/// The format of an envelope's payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// JSON text. Format byte 1.
    #[default]
    Json,
    /// Postcard binary. Format byte 2.
    Postcard,
}

impl Format {
    /// Every format, in the order of their bytes.
    pub const ALL: [Self; 2] = [Self::Json, Self::Postcard];

    /// The byte that marks this format in an envelope. Stable: it is in
    /// the stored data.
    #[must_use]
    pub const fn byte(self) -> u8 {
        match self {
            Self::Json => 1,
            Self::Postcard => 2,
        }
    }

    /// The format a byte marks, if it marks one.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            1 => Some(Self::Json),
            2 => Some(Self::Postcard),
            _ => None,
        }
    }

    /// The format's name: `json` or `postcard`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Postcard => "postcard",
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn codec(what: impl fmt::Display) -> StoreError {
    StoreError::Codec(what.to_string())
}

/// A stored value, taken apart: its format, its schema version and its
/// payload. See the [module documentation](self#the-envelope).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Envelope<'a> {
    /// The format of the payload.
    pub format: Format,
    /// The version of the shape the payload has. Never zero.
    pub schema_version: u16,
    /// The encoded value.
    pub payload: &'a [u8],
}

impl<'a> Envelope<'a> {
    /// The bytes before the payload: the format and the schema version.
    pub const HEADER_LEN: usize = 3;

    /// Takes a stored value apart, without reading its payload.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Codec`] if `bytes` is shorter than a
    /// header, its first byte marks no format, or its schema version is
    /// zero.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let Some((header, payload)) = bytes.split_first_chunk::<3>() else {
            return Err(codec(format_args!(
                "truncated envelope: {} byte(s), a header has {}",
                bytes.len(),
                Self::HEADER_LEN
            )));
        };
        let [format, high, low] = *header;
        let format = Format::from_byte(format).ok_or_else(|| {
            codec(format_args!(
                "unknown format byte {format}: expected 1 (json) or 2 (postcard)"
            ))
        })?;
        let schema_version = u16::from_be_bytes([high, low]);
        check_schema(schema_version)?;
        Ok(Self {
            format,
            schema_version,
            payload,
        })
    }

    /// The header of a value in `format` at `schema_version`, with room
    /// reserved for a payload.
    fn header(format: Format, schema_version: u16) -> Result<Vec<u8>> {
        check_schema(schema_version)?;
        let mut bytes = Vec::with_capacity(128);
        bytes.push(format.byte());
        bytes.extend_from_slice(&schema_version.to_be_bytes());
        Ok(bytes)
    }

    /// The envelope as the store holds it.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Codec`] if the schema version is zero.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = Self::header(self.format, self.schema_version)?;
        bytes.extend_from_slice(self.payload);
        Ok(bytes)
    }
}

fn check_schema(schema_version: u16) -> Result<()> {
    if schema_version == 0 {
        Err(codec("schema version 0 is not a version"))
    } else {
        Ok(())
    }
}

/// Writes and reads enveloped values.
pub trait Codec {
    /// Encodes `v` as an envelope at schema version `schema`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Codec`] if `schema` is zero or the value
    /// cannot be written in the codec's format.
    fn encode<T: Serialize>(&self, v: &T, schema: u16) -> Result<Vec<u8>>;

    /// Decodes an envelope into a `T` and the schema version it was
    /// written at.
    ///
    /// The payload is read as a `T` whatever the version says. A caller
    /// that stores more than one shape of a type looks at the version
    /// first, with [`Envelope::parse`], and decodes into the shape it
    /// names; one that knows a single shape uses
    /// [`decode_as`](Self::decode_as).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Codec`] if the envelope is truncated, its
    /// format is not one the codec reads, its schema version is zero,
    /// or its payload is not a whole, valid `T`.
    fn decode<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<(T, u16)>;

    /// Decodes an envelope that must be at schema version `schema`.
    ///
    /// The version is checked before the payload is read, so a value of
    /// another shape is refused for its version and not misread.
    ///
    /// # Errors
    ///
    /// As [`decode`](Self::decode), and [`StoreError::Codec`] if the
    /// envelope is at another schema version.
    fn decode_as<T: DeserializeOwned>(&self, bytes: &[u8], schema: u16) -> Result<T> {
        let found = Envelope::parse(bytes)?.schema_version;
        if found != schema {
            return Err(codec(format_args!(
                "schema mismatch: expected version {schema}, found version {found}"
            )));
        }
        self.decode(bytes).map(|(value, _)| value)
    }
}

fn encode_in<T: Serialize>(format: Format, v: &T, schema: u16) -> Result<Vec<u8>> {
    let mut bytes = Envelope::header(format, schema)?;
    match format {
        Format::Json => serde_json::to_writer(&mut bytes, v)
            .map_err(|error| codec(format_args!("cannot encode as json: {error}")))?,
        Format::Postcard => {
            bytes = postcard::to_extend(v, bytes)
                .map_err(|error| codec(format_args!("cannot encode as postcard: {error}")))?;
        }
    }
    Ok(bytes)
}

fn decode_payload<T: DeserializeOwned>(envelope: &Envelope<'_>) -> Result<T> {
    let invalid = |error: &dyn fmt::Display| {
        codec(format_args!(
            "invalid {} payload at schema version {}: {error}",
            envelope.format, envelope.schema_version
        ))
    };
    match envelope.format {
        Format::Json => serde_json::from_slice(envelope.payload).map_err(|error| invalid(&error)),
        Format::Postcard => {
            let (value, rest) =
                postcard::take_from_bytes(envelope.payload).map_err(|error| invalid(&error))?;
            if rest.is_empty() {
                Ok(value)
            } else {
                // Postcard does not describe itself: bytes left over mean
                // the payload is not of this type, or not of this shape.
                Err(invalid(&format_args!(
                    "{} byte(s) left over after the value",
                    rest.len()
                )))
            }
        }
    }
}

/// Decodes `bytes`, which must be in `format` if one is given.
fn decode_in<T: DeserializeOwned>(only: Option<Format>, bytes: &[u8]) -> Result<(T, u16)> {
    let envelope = Envelope::parse(bytes)?;
    if let Some(expected) = only {
        if envelope.format != expected {
            return Err(codec(format_args!(
                "wrong format byte {}: expected {} ({expected}), found {}",
                envelope.format.byte(),
                expected.byte(),
                envelope.format
            )));
        }
    }
    Ok((decode_payload(&envelope)?, envelope.schema_version))
}

/// Writes and reads JSON, and refuses postcard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonCodec;

impl Codec for JsonCodec {
    fn encode<T: Serialize>(&self, v: &T, schema: u16) -> Result<Vec<u8>> {
        encode_in(Format::Json, v, schema)
    }

    fn decode<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<(T, u16)> {
        decode_in(Some(Format::Json), bytes)
    }
}

/// Writes and reads postcard, and refuses JSON.
///
/// See the [module documentation](self#which-format) for what postcard
/// asks of the types it carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostcardCodec;

impl Codec for PostcardCodec {
    fn encode<T: Serialize>(&self, v: &T, schema: u16) -> Result<Vec<u8>> {
        encode_in(Format::Postcard, v, schema)
    }

    fn decode<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<(T, u16)> {
        decode_in(Some(Format::Postcard), bytes)
    }
}

/// Reads either format, by the format byte, and writes the one it was
/// configured with. The default writes JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnyCodec {
    default: Format,
}

impl AnyCodec {
    /// A codec that writes `default`.
    #[must_use]
    pub const fn new(default: Format) -> Self {
        Self { default }
    }

    /// The format the codec writes.
    #[must_use]
    pub const fn default_format(&self) -> Format {
        self.default
    }
}

impl Codec for AnyCodec {
    fn encode<T: Serialize>(&self, v: &T, schema: u16) -> Result<Vec<u8>> {
        encode_in(self.default, v, schema)
    }

    fn decode<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<(T, u16)> {
        decode_in(None, bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use proptest::prelude::*;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "kebab-case")]
    enum State {
        Waiting,
        Running { since: u64 },
        Done(String),
    }

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct Sample {
        id: String,
        count: u32,
        tags: Vec<String>,
        state: State,
        limit: Option<u64>,
        usage: BTreeMap<String, u16>,
    }

    fn sample() -> Sample {
        Sample {
            id: "w1".into(),
            count: 300,
            tags: vec!["a".into(), "bc".into()],
            state: State::Running { since: 5 },
            limit: Some(1),
            usage: BTreeMap::from([("h100".into(), 8), ("a100".into(), 2)]),
        }
    }

    fn codec_error<T: fmt::Debug>(result: Result<T>) -> String {
        match result {
            Err(StoreError::Codec(text)) => text,
            other => panic!("expected a codec error, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------
    // Stability: the bytes on disk
    // -----------------------------------------------------------------

    #[test]
    fn the_format_bytes_and_the_first_schema_version_are_pinned() {
        assert_eq!(Format::Json.byte(), 1);
        assert_eq!(Format::Postcard.byte(), 2);
        assert_eq!(Format::ALL.map(Format::byte), [1, 2]);
        assert_eq!(SCHEMA_V1, 1);
        assert_eq!(Envelope::HEADER_LEN, 3);
        assert_eq!(Format::default(), Format::Json);
        assert_eq!(AnyCodec::default().default_format(), Format::Json);
        for byte in 0..=u8::MAX {
            let format = Format::from_byte(byte);
            assert_eq!(format.is_some(), byte == 1 || byte == 2, "{byte}");
            if let Some(format) = format {
                assert_eq!(format.byte(), byte);
            }
        }
        assert_eq!(Format::Json.to_string(), "json");
        assert_eq!(Format::Postcard.to_string(), "postcard");
        assert_eq!(
            serde_json::to_string(&Format::Postcard).unwrap(),
            r#""postcard""#
        );
        assert_eq!(
            serde_json::from_str::<Format>(r#""json""#).unwrap(),
            Format::Json
        );
    }

    /// The exact bytes of a JSON value. A change here is a change of
    /// the format on disk.
    #[test]
    fn a_json_envelope_is_pinned_byte_for_byte() {
        let bytes = JsonCodec.encode(&sample(), SCHEMA_V1).unwrap();
        let payload = concat!(
            r#"{"id":"w1","count":300,"tags":["a","bc"],"#,
            r#""state":{"running":{"since":5}},"limit":1,"#,
            r#""usage":{"a100":2,"h100":8}}"#
        );
        let mut expected = vec![1, 0, 1];
        expected.extend_from_slice(payload.as_bytes());
        assert_eq!(bytes, expected);
    }

    /// The exact bytes of a postcard value.
    #[test]
    fn a_postcard_envelope_is_pinned_byte_for_byte() {
        let bytes = PostcardCodec.encode(&sample(), SCHEMA_V1).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            2, 0, 1,                         // postcard, schema version 1
            2, b'w', b'1',                   // id
            0xac, 0x02,                      // count: 300 as a varint
            2, 1, b'a', 2, b'b', b'c',       // tags
            1, 5,                            // state: variant 1, since 5
            1, 1,                            // limit: Some(1)
            2,                               // usage: two entries, in key order
            4, b'a', b'1', b'0', b'0', 2,
            4, b'h', b'1', b'0', b'0', 8,
        ];
        assert_eq!(bytes, expected);
    }

    #[test]
    fn the_schema_version_is_written_big_endian() {
        for (schema, header) in [
            (1u16, [0u8, 1]),
            (2, [0, 2]),
            (255, [0, 255]),
            (256, [1, 0]),
            (0x1234, [0x12, 0x34]),
            (u16::MAX, [255, 255]),
        ] {
            for (format, codec) in [
                (1u8, AnyCodec::new(Format::Json)),
                (2, AnyCodec::new(Format::Postcard)),
            ] {
                let bytes = codec.encode(&7u8, schema).unwrap();
                assert_eq!(bytes[..3], [format, header[0], header[1]]);
                let (value, found): (u8, u16) = codec.decode(&bytes).unwrap();
                assert_eq!((value, found), (7, schema));
                assert_eq!(Envelope::parse(&bytes).unwrap().schema_version, schema);
            }
        }
    }

    #[test]
    fn an_envelope_is_its_header_and_its_payload_untouched() {
        let bytes = JsonCodec.encode(&"x", 7).unwrap();
        let envelope = Envelope::parse(&bytes).unwrap();
        assert_eq!(
            envelope,
            Envelope {
                format: Format::Json,
                schema_version: 7,
                payload: br#""x""#,
            }
        );
        assert_eq!(envelope.to_bytes().unwrap(), bytes);

        // The payload is not looked at: any bytes pass through.
        let raw = Envelope {
            format: Format::Postcard,
            schema_version: 0x0102,
            payload: &[0xff, 0x00, 0x7f],
        };
        assert_eq!(raw.to_bytes().unwrap(), [2, 1, 2, 0xff, 0x00, 0x7f]);
        assert_eq!(Envelope::parse(&raw.to_bytes().unwrap()).unwrap(), raw);

        // An empty payload is a whole envelope.
        let empty = Envelope::parse(&[1, 0, 1]).unwrap();
        assert!(empty.payload.is_empty());
    }

    /// Measures what the envelope costs and what each format takes.
    #[test]
    fn the_envelope_costs_three_bytes_and_postcard_is_the_smaller_format() {
        let value = sample();
        let json = JsonCodec.encode(&value, SCHEMA_V1).unwrap();
        let postcard = PostcardCodec.encode(&value, SCHEMA_V1).unwrap();
        assert_eq!(json.len(), serde_json::to_vec(&value).unwrap().len() + 3);
        assert_eq!(
            postcard.len(),
            postcard::to_allocvec(&value).unwrap().len() + 3
        );
        // Pinned sizes: a change of either means the encoding changed.
        assert_eq!(json.len(), 3 + 111);
        assert_eq!(postcard.len(), 3 + 28);
        assert!(postcard.len() * 3 < json.len());
    }

    /// Measures determinism: many encodings of one value are one
    /// encoding, whatever order its parts were inserted in.
    #[test]
    fn one_value_has_one_encoding() {
        for codec in [AnyCodec::new(Format::Json), AnyCodec::new(Format::Postcard)] {
            let mut distinct = BTreeSet::new();
            for round in 0..200u16 {
                let mut value = sample();
                // The same map, built in another order each round.
                let mut entries: Vec<(String, u16)> =
                    (0..16).map(|n| (format!("model-{n:02}"), n)).collect();
                entries.rotate_left(usize::from(round % 16));
                if round % 2 == 1 {
                    entries.reverse();
                }
                value.usage = entries.into_iter().collect();
                distinct.insert(codec.encode(&value, SCHEMA_V1).unwrap());
            }
            assert_eq!(distinct.len(), 1, "{codec:?}");
        }
    }

    // -----------------------------------------------------------------
    // Correctness: what goes in comes out
    // -----------------------------------------------------------------

    #[test]
    fn each_codec_reads_what_it_wrote() {
        let value = sample();
        let json = JsonCodec.encode(&value, 3).unwrap();
        assert_eq!(
            JsonCodec.decode::<Sample>(&json).unwrap(),
            (value.clone(), 3)
        );
        let postcard = PostcardCodec.encode(&value, 4).unwrap();
        assert_eq!(
            PostcardCodec.decode::<Sample>(&postcard).unwrap(),
            (value.clone(), 4)
        );
        assert_eq!(JsonCodec.decode_as::<Sample>(&json, 3).unwrap(), value);
        assert_eq!(
            PostcardCodec.decode_as::<Sample>(&postcard, 4).unwrap(),
            value
        );
    }

    #[test]
    fn the_any_codec_reads_both_and_writes_its_default() {
        let value = sample();
        let json = JsonCodec.encode(&value, SCHEMA_V1).unwrap();
        let postcard = PostcardCodec.encode(&value, SCHEMA_V1).unwrap();
        for default in Format::ALL {
            let any = AnyCodec::new(default);
            assert_eq!(any.default_format(), default);
            assert_eq!(any.decode::<Sample>(&json).unwrap(), (value.clone(), 1));
            assert_eq!(any.decode::<Sample>(&postcard).unwrap(), (value.clone(), 1));
            let written = any.encode(&value, SCHEMA_V1).unwrap();
            assert_eq!(written[0], default.byte());
            assert_eq!(
                written,
                if default == Format::Json {
                    json.clone()
                } else {
                    postcard.clone()
                }
            );
        }
    }

    #[test]
    fn a_store_can_move_from_one_format_to_the_other() {
        // Values written before the switch stay readable after it, and
        // a rewrite brings each to the new format.
        let old = AnyCodec::new(Format::Json);
        let new = AnyCodec::new(Format::Postcard);
        let stored = old.encode(&sample(), SCHEMA_V1).unwrap();
        let (value, schema): (Sample, u16) = new.decode(&stored).unwrap();
        let rewritten = new.encode(&value, schema).unwrap();
        assert_eq!(
            Envelope::parse(&rewritten).unwrap().format,
            Format::Postcard
        );
        assert_eq!(
            old.decode::<Sample>(&rewritten).unwrap(),
            (sample(), SCHEMA_V1)
        );
    }

    #[test]
    fn values_of_every_plain_shape_round_trip() {
        fn check<T: Serialize + DeserializeOwned + PartialEq + fmt::Debug>(value: T) {
            for codec in [AnyCodec::new(Format::Json), AnyCodec::new(Format::Postcard)] {
                let bytes = codec.encode(&value, SCHEMA_V1).unwrap();
                let (back, schema): (T, u16) = codec.decode(&bytes).unwrap();
                assert_eq!(back, value, "{codec:?}");
                assert_eq!(schema, SCHEMA_V1);
            }
        }
        check(());
        check(true);
        check(0u8);
        check(u64::MAX);
        check(i64::MIN);
        check(String::new());
        check("snow ☃ and a quote \" and a newline \n".to_owned());
        check(Vec::<u8>::new());
        check((0..=255u8).collect::<Vec<u8>>());
        check(None::<u32>);
        check(Some(Some(3u32)));
        check((1u8, "two".to_owned(), [3u16; 3]));
        check(BTreeMap::from([
            (1u32, "a".to_owned()),
            (2, "b".to_owned()),
        ]));
        check(State::Waiting);
        check(State::Done("ok".into()));
        check(vec![sample(), sample()]);
    }

    // -----------------------------------------------------------------
    // Failing clearly
    // -----------------------------------------------------------------

    #[test]
    fn a_truncated_header_is_refused() {
        for bytes in [&[][..], &[1], &[1, 0], &[2], &[2, 0]] {
            for text in [
                codec_error(Envelope::parse(bytes)),
                codec_error(JsonCodec.decode::<Sample>(bytes)),
                codec_error(PostcardCodec.decode::<Sample>(bytes)),
                codec_error(AnyCodec::default().decode::<Sample>(bytes)),
                codec_error(AnyCodec::default().decode_as::<Sample>(bytes, 1)),
            ] {
                assert_eq!(
                    text,
                    format!(
                        "truncated envelope: {} byte(s), a header has 3",
                        bytes.len()
                    )
                );
            }
        }
    }

    #[test]
    fn an_unknown_format_byte_is_refused() {
        for byte in [0u8, 3, 4, b'{', 0x7f, 0xff] {
            let bytes = [byte, 0, 1, b'1'];
            for text in [
                codec_error(Envelope::parse(&bytes)),
                codec_error(JsonCodec.decode::<u8>(&bytes)),
                codec_error(PostcardCodec.decode::<u8>(&bytes)),
                codec_error(AnyCodec::default().decode::<u8>(&bytes)),
            ] {
                assert_eq!(
                    text,
                    format!("unknown format byte {byte}: expected 1 (json) or 2 (postcard)")
                );
            }
        }
    }

    #[test]
    fn a_single_format_codec_refuses_the_other_format() {
        let json = JsonCodec.encode(&sample(), SCHEMA_V1).unwrap();
        let postcard = PostcardCodec.encode(&sample(), SCHEMA_V1).unwrap();
        assert_eq!(
            codec_error(PostcardCodec.decode::<Sample>(&json)),
            "wrong format byte 1: expected 2 (postcard), found json"
        );
        assert_eq!(
            codec_error(JsonCodec.decode::<Sample>(&postcard)),
            "wrong format byte 2: expected 1 (json), found postcard"
        );
        assert!(PostcardCodec.decode_as::<Sample>(&json, SCHEMA_V1).is_err());
    }

    #[test]
    fn schema_version_zero_is_refused_both_ways() {
        let zero = "schema version 0 is not a version";
        assert_eq!(codec_error(JsonCodec.encode(&1u8, 0)), zero);
        assert_eq!(codec_error(PostcardCodec.encode(&1u8, 0)), zero);
        assert_eq!(codec_error(AnyCodec::default().encode(&1u8, 0)), zero);
        assert_eq!(codec_error(JsonCodec.decode::<u8>(&[1, 0, 0, b'1'])), zero);
        assert_eq!(codec_error(PostcardCodec.decode::<u8>(&[2, 0, 0, 1])), zero);
        assert_eq!(codec_error(Envelope::parse(&[1, 0, 0])), zero);
        let envelope = Envelope {
            format: Format::Json,
            schema_version: 0,
            payload: b"1",
        };
        assert_eq!(codec_error(envelope.to_bytes()), zero);
    }

    #[test]
    fn a_schema_mismatch_is_refused_before_the_payload_is_read() {
        for codec in [AnyCodec::new(Format::Json), AnyCodec::new(Format::Postcard)] {
            let bytes = codec.encode(&sample(), 2).unwrap();
            assert_eq!(
                codec_error(codec.decode_as::<Sample>(&bytes, 1)),
                "schema mismatch: expected version 1, found version 2"
            );
            assert_eq!(
                codec_error(codec.decode_as::<Sample>(&bytes, 3)),
                "schema mismatch: expected version 3, found version 2"
            );
            assert_eq!(codec.decode_as::<Sample>(&bytes, 2).unwrap(), sample());

            // A payload that could not be read as the type at all is
            // still reported as the mismatch it is.
            let mut garbage = bytes[..3].to_vec();
            garbage.extend_from_slice(&[0xff; 8]);
            assert!(
                codec_error(codec.decode_as::<Sample>(&garbage, 1)).starts_with("schema mismatch")
            );
            // And at the right version, as an invalid payload.
            assert!(codec_error(codec.decode_as::<Sample>(&garbage, 2)).starts_with("invalid "));
        }
    }

    /// Every way of cutting a value short is refused: no prefix of an
    /// encoding is read as a value.
    #[test]
    fn every_truncation_of_a_value_is_refused() {
        for codec in [AnyCodec::new(Format::Json), AnyCodec::new(Format::Postcard)] {
            let bytes = codec.encode(&sample(), SCHEMA_V1).unwrap();
            let mut refused = 0;
            for len in 0..bytes.len() {
                let text = codec_error(codec.decode::<Sample>(&bytes[..len]));
                if len < 3 {
                    assert!(text.starts_with("truncated envelope"), "{text}");
                } else {
                    assert!(
                        text.starts_with(&format!(
                            "invalid {} payload at schema version 1: ",
                            codec.default_format()
                        )),
                        "{text}"
                    );
                }
                refused += 1;
            }
            assert_eq!(refused, bytes.len());
            assert!(codec.decode::<Sample>(&bytes).is_ok());
        }
    }

    #[test]
    fn bytes_after_a_value_are_refused() {
        let mut json = JsonCodec.encode(&sample(), SCHEMA_V1).unwrap();
        json.push(b'}');
        assert!(codec_error(JsonCodec.decode::<Sample>(&json)).contains("trailing characters"));

        let mut postcard = PostcardCodec.encode(&sample(), SCHEMA_V1).unwrap();
        postcard.extend_from_slice(&[0, 0]);
        assert_eq!(
            codec_error(PostcardCodec.decode::<Sample>(&postcard)),
            "invalid postcard payload at schema version 1: 2 byte(s) left over after the value"
        );
    }

    #[test]
    fn a_payload_of_another_type_is_refused() {
        let number = JsonCodec.encode(&7u32, SCHEMA_V1).unwrap();
        let text = codec_error(JsonCodec.decode::<Sample>(&number));
        assert!(
            text.starts_with("invalid json payload at schema version 1: "),
            "{text}"
        );

        // A missing field, an unknown variant, a number out of range.
        for payload in [
            r#"{"id":"w1"}"#,
            r#"{"id":"w1","count":300,"tags":[],"state":"paused","limit":null,"usage":{}}"#,
            r#"{"id":"w1","count":-1,"tags":[],"state":"waiting","limit":null,"usage":{}}"#,
            "",
            "nul",
        ] {
            let mut bytes = vec![1, 0, 1];
            bytes.extend_from_slice(payload.as_bytes());
            codec_error(JsonCodec.decode::<Sample>(&bytes));
        }

        // Postcard: a variant index that is no variant, a length that
        // runs past the end.
        codec_error(PostcardCodec.decode::<State>(&[2, 0, 1, 9]));
        codec_error(PostcardCodec.decode::<String>(&[2, 0, 1, 200, b'a']));
        codec_error(PostcardCodec.decode::<bool>(&[2, 0, 1, 2]));
    }

    #[test]
    fn a_value_json_cannot_write_is_refused_on_encode() {
        // JSON has no map keys but strings and numbers.
        let map = BTreeMap::from([((1u8, 2u8), 3u8)]);
        let text = codec_error(JsonCodec.encode(&map, SCHEMA_V1));
        assert!(text.starts_with("cannot encode as json: "), "{text}");
        // Postcard writes it.
        let bytes = PostcardCodec.encode(&map, SCHEMA_V1).unwrap();
        assert_eq!(
            PostcardCodec
                .decode::<BTreeMap<(u8, u8), u8>>(&bytes)
                .unwrap()
                .0,
            map
        );
    }

    /// What postcard cannot carry, it refuses; it does not misread it.
    #[test]
    fn postcard_refuses_types_that_need_a_self_describing_format() {
        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        #[serde(tag = "kind")]
        enum Tagged {
            A { x: u8 },
        }
        let value = Tagged::A { x: 1 };
        let json = JsonCodec.encode(&value, SCHEMA_V1).unwrap();
        assert_eq!(JsonCodec.decode::<Tagged>(&json).unwrap().0, value);
        let postcard = PostcardCodec.encode(&value, SCHEMA_V1).unwrap();
        let text = codec_error(PostcardCodec.decode::<Tagged>(&postcard));
        assert!(text.starts_with("invalid postcard payload"), "{text}");
    }

    // -----------------------------------------------------------------
    // Properties
    // -----------------------------------------------------------------

    fn any_state() -> impl Strategy<Value = State> {
        prop_oneof![
            Just(State::Waiting),
            any::<u64>().prop_map(|since| State::Running { since }),
            ".{0,8}".prop_map(State::Done),
        ]
    }

    fn any_sample() -> impl Strategy<Value = Sample> {
        (
            ".{0,12}",
            any::<u32>(),
            proptest::collection::vec(".{0,6}", 0..4),
            any_state(),
            proptest::option::of(any::<u64>()),
            proptest::collection::btree_map("[a-z]{1,6}", any::<u16>(), 0..4),
        )
            .prop_map(|(id, count, tags, state, limit, usage)| Sample {
                id,
                count,
                tags,
                state,
                limit,
                usage,
            })
    }

    proptest! {
        #[test]
        fn any_value_round_trips_through_any_codec(
            value in any_sample(),
            schema in 1..=u16::MAX,
            postcard in any::<bool>(),
        ) {
            let format = if postcard { Format::Postcard } else { Format::Json };
            let codec = AnyCodec::new(format);
            let bytes = codec.encode(&value, schema).unwrap();
            prop_assert_eq!(bytes[0], format.byte());
            prop_assert_eq!(codec.decode::<Sample>(&bytes).unwrap(), (value.clone(), schema));
            // Either default reads it.
            prop_assert_eq!(AnyCodec::default().decode::<Sample>(&bytes).unwrap().0, value.clone());
            // Encoding again gives the same bytes.
            prop_assert_eq!(codec.encode(&value, schema).unwrap(), bytes);
        }

        #[test]
        fn arbitrary_bytes_decode_or_fail_with_a_codec_error(
            bytes in proptest::collection::vec(any::<u8>(), 0..64),
            format in 0u8..4,
        ) {
            let mut input = vec![format];
            input.extend_from_slice(&bytes);
            for result in [
                JsonCodec.decode::<Sample>(&input),
                PostcardCodec.decode::<Sample>(&input),
                AnyCodec::default().decode::<Sample>(&input),
            ] {
                match result {
                    Ok((value, schema)) => {
                        // Whatever decodes is a real value at a real version.
                        prop_assert!(schema > 0);
                        let again = AnyCodec::new(Format::from_byte(format).unwrap())
                            .encode(&value, schema)
                            .unwrap();
                        prop_assert_eq!(
                            AnyCodec::default().decode::<Sample>(&again).unwrap().0,
                            value
                        );
                    }
                    Err(StoreError::Codec(_)) => {}
                    Err(other) => prop_assert!(false, "{:?}", other),
                }
            }
        }
    }
}
