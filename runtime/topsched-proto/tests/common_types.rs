//! The shared types: that they mirror the core one to one, convert both
//! ways without loss, refuse what the schema forbids with the right path,
//! and encode the same way every time.

mod schema;

use std::collections::BTreeMap;

use prost::Message;
use topsched_model::ids::DomainId;
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::topology::TopologyLevel;
use topsched_proto::convert::{
    detail_from_status, enum_from_i32, error_detail, grpc_code, labels_from_proto, labels_to_proto,
    page_size, sorted_unique, status_from_detail, MAX_PAGE_SIZE,
};
use topsched_proto::{v1, ConvertError};

use schema::{api, upper_snake};

/// The values of an enum of the API, as `(name, number)`, in order.
fn enum_values(name: &str) -> Vec<(String, i32)> {
    api()
        .file
        .iter()
        .flat_map(|file| file.enum_type.iter())
        .find(|enumeration| enumeration.name() == name)
        .unwrap_or_else(|| panic!("no enum {name}"))
        .value
        .iter()
        .map(|value| (value.name().to_owned(), value.number()))
        .collect()
}

// ---------------------------------------------------------------------
// One to one with the core
// ---------------------------------------------------------------------

#[test]
fn reason_codes_mirror_the_core_one_to_one_in_declaration_order() {
    let mut expected = vec![("REASON_CODE_UNSPECIFIED".to_owned(), 0)];
    for (index, code) in ReasonCode::ALL.into_iter().enumerate() {
        expected.push((format!("REASON_CODE_{}", code.as_str()), index as i32 + 1));
    }
    // Read from the schema itself, not from the generated code.
    assert_eq!(enum_values("ReasonCode"), expected);

    for (index, code) in ReasonCode::ALL.into_iter().enumerate() {
        let wire = v1::ReasonCode::from(code);
        assert_ne!(wire, v1::ReasonCode::Unspecified, "{code}");
        assert_eq!(wire as i32, index as i32 + 1, "{code}");
        assert_eq!(wire.as_str_name(), format!("REASON_CODE_{}", code.as_str()));
        // By reference too, and back by the standard `TryFrom`.
        assert_eq!(v1::ReasonCode::from(&code), wire);
        assert_eq!(ReasonCode::try_from(wire), Ok(code));
        assert_eq!(
            enum_from_i32::<v1::ReasonCode>(wire as i32, "code"),
            Ok(wire)
        );
    }
}

#[test]
fn topology_levels_mirror_the_core_one_to_one_from_widest_to_narrowest() {
    let mut expected = vec![("TOPOLOGY_LEVEL_UNSPECIFIED".to_owned(), 0)];
    for (index, level) in TopologyLevel::ALL.into_iter().enumerate() {
        expected.push((
            format!("TOPOLOGY_LEVEL_{}", upper_snake(&format!("{level:?}"))),
            index as i32 + 1,
        ));
    }
    assert_eq!(enum_values("TopologyLevel"), expected);
    for level in TopologyLevel::ALL {
        let wire = v1::TopologyLevel::from(level);
        assert_eq!(v1::TopologyLevel::from(&level), wire);
        assert_eq!(TopologyLevel::try_from(wire), Ok(level));
        assert_eq!(
            enum_from_i32::<v1::TopologyLevel>(wire as i32, "level"),
            Ok(wire)
        );
    }
    // The wire keeps the core's order: wider is less.
    let numbers: Vec<i32> = TopologyLevel::ALL
        .into_iter()
        .map(|level| v1::TopologyLevel::from(level) as i32)
        .collect();
    assert!(numbers.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn error_codes_are_the_documented_ones() {
    let names: Vec<String> = enum_values("ErrorCode")
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        names,
        [
            "ERROR_CODE_UNSPECIFIED",
            "ERROR_CODE_INVALID_ARGUMENT",
            "ERROR_CODE_NOT_FOUND",
            "ERROR_CODE_ALREADY_EXISTS",
            "ERROR_CODE_FAILED_PRECONDITION",
            "ERROR_CODE_NOT_LEADER",
            "ERROR_CODE_CONFLICT",
            "ERROR_CODE_RESOURCE_EXHAUSTED",
            "ERROR_CODE_INTERNAL",
        ]
    );
    let codes = [
        (v1::ErrorCode::Unspecified, tonic::Code::Unknown),
        (v1::ErrorCode::InvalidArgument, tonic::Code::InvalidArgument),
        (v1::ErrorCode::NotFound, tonic::Code::NotFound),
        (v1::ErrorCode::AlreadyExists, tonic::Code::AlreadyExists),
        (
            v1::ErrorCode::FailedPrecondition,
            tonic::Code::FailedPrecondition,
        ),
        (v1::ErrorCode::NotLeader, tonic::Code::Unavailable),
        (v1::ErrorCode::Conflict, tonic::Code::Aborted),
        (
            v1::ErrorCode::ResourceExhausted,
            tonic::Code::ResourceExhausted,
        ),
        (v1::ErrorCode::Internal, tonic::Code::Internal),
    ];
    for (code, grpc) in codes {
        assert_eq!(grpc_code(code), grpc, "{code:?}");
    }
}

// ---------------------------------------------------------------------
// Enums on the way in
// ---------------------------------------------------------------------

#[test]
fn an_unknown_or_unspecified_enum_is_refused() {
    // On the way in an enum is a number: known and specified, or refused
    // at the path given.
    assert_eq!(
        enum_from_i32::<v1::ReasonCode>(0, "code"),
        Err(ConvertError::Unspecified {
            path: "code".into()
        })
    );
    for value in [16, 99, -1, i32::MAX, i32::MIN] {
        assert_eq!(
            enum_from_i32::<v1::ReasonCode>(value, "code"),
            Err(ConvertError::UnknownEnum {
                path: "code".into(),
                value
            })
        );
    }
    assert_eq!(
        enum_from_i32::<v1::TopologyLevel>(0, ""),
        Err(ConvertError::Unspecified {
            path: String::new()
        })
    );
    assert_eq!(
        enum_from_i32::<v1::TopologyLevel>(9, ""),
        Err(ConvertError::UnknownEnum {
            path: String::new(),
            value: 9
        })
    );
    // And the generated enum's own unspecified value is no core value.
    assert_eq!(
        ReasonCode::try_from(v1::ReasonCode::Unspecified),
        Err(ConvertError::Unspecified {
            path: String::new()
        })
    );
    assert_eq!(
        TopologyLevel::try_from(v1::TopologyLevel::Unspecified),
        Err(ConvertError::Unspecified {
            path: String::new()
        })
    );
}

// ---------------------------------------------------------------------
// Reasons
// ---------------------------------------------------------------------

fn located() -> Reason {
    Reason::new(ReasonCode::NoNvlinkDomainFits)
        .at_level(TopologyLevel::NvlinkDomain)
        .in_domain(DomainId::new(7))
        .with_detail("72 GPUs asked, 64 free")
        .with_count(3)
}

#[test]
fn a_reason_converts_both_ways_without_loss() {
    for reason in [
        Reason::new(ReasonCode::QuotaExceeded),
        located(),
        Reason::new(ReasonCode::HealthExcluded).in_domain(DomainId::new(0)),
        Reason::new(ReasonCode::TimeBudgetExceeded).with_count(u32::MAX),
        Reason::new(ReasonCode::InsufficientCapacity).with_count(0),
    ] {
        let wire = v1::Reason::from(&reason);
        assert_eq!(Reason::try_from(wire.clone()), Ok(reason.clone()));
        // And through the bytes.
        let decoded = v1::Reason::decode(wire.encode_to_vec().as_slice()).unwrap();
        assert_eq!(decoded, wire);
        assert_eq!(Reason::try_from(decoded), Ok(reason));
    }
    let wire = v1::Reason::from(&located());
    assert_eq!(wire.code, v1::ReasonCode::NoNvlinkDomainFits as i32);
    assert_eq!(wire.level, Some(v1::TopologyLevel::NvlinkDomain as i32));
    assert_eq!(wire.domain_id, Some(7));
    // Absent is absent, not zero.
    let bare = v1::Reason::from(&Reason::new(ReasonCode::QuotaExceeded));
    assert_eq!((bare.level, bare.domain_id), (None, None));
}

#[test]
fn a_reason_with_a_bad_enum_is_refused_at_its_field() {
    let mut wire = v1::Reason::from(&located());
    wire.code = 0;
    assert_eq!(
        Reason::try_from(wire.clone()),
        Err(ConvertError::Unspecified {
            path: "code".into()
        })
    );
    wire.code = 77;
    assert_eq!(
        Reason::try_from(wire.clone()),
        Err(ConvertError::UnknownEnum {
            path: "code".into(),
            value: 77
        })
    );
    let mut wire = v1::Reason::from(&located());
    wire.level = Some(0);
    assert_eq!(
        Reason::try_from(wire.clone()),
        Err(ConvertError::Unspecified {
            path: "level".into()
        })
    );
    wire.level = Some(42);
    assert_eq!(
        Reason::try_from(wire),
        Err(ConvertError::UnknownEnum {
            path: "level".into(),
            value: 42
        })
    );
}

#[test]
fn a_reason_encodes_to_the_pinned_bytes() {
    // The wire format is what clients have compiled against: field
    // numbers, and how each field is written.
    let bytes = v1::Reason::from(
        &Reason::new(ReasonCode::QuotaExceeded)
            .at_level(TopologyLevel::Leaf)
            .in_domain(DomainId::new(7))
            .with_detail("x")
            .with_count(3),
    )
    .encode_to_vec();
    assert_eq!(
        bytes,
        [0x08, 0x01, 0x10, 0x04, 0x18, 0x07, 0x22, 0x01, b'x', 0x28, 0x03]
    );
    // A present zero is written; an absent one is not.
    let zero = v1::Reason {
        code: 1,
        level: None,
        domain_id: Some(0),
        detail: String::new(),
        count: 0,
    };
    assert_eq!(zero.encode_to_vec(), [0x08, 0x01, 0x18, 0x00]);
}

#[test]
fn a_trail_converts_both_ways_and_keeps_its_order() {
    let mut trail = ReasonTrail::new();
    trail.push(Reason::new(ReasonCode::RailAlignmentImpossible).with_count(4));
    trail.push(located());
    trail.push(Reason::new(ReasonCode::QuotaExceeded));
    // Merged into the first entry by the core, before it ever travels.
    trail.push(Reason::new(ReasonCode::RailAlignmentImpossible).with_count(2));
    let wire = v1::ReasonTrail::from(&trail);
    assert_eq!(wire.reasons.len(), 3);
    assert_eq!(wire.reasons[0].count, 6);
    let back = ReasonTrail::try_from(wire).unwrap();
    assert_eq!(back, trail);
    let codes: Vec<ReasonCode> = back.reasons().iter().map(|reason| reason.code).collect();
    assert_eq!(
        codes,
        [
            ReasonCode::RailAlignmentImpossible,
            ReasonCode::NoNvlinkDomainFits,
            ReasonCode::QuotaExceeded
        ]
    );
    assert_eq!(
        ReasonTrail::try_from(v1::ReasonTrail::default()),
        Ok(ReasonTrail::new())
    );
}

#[test]
fn a_trail_with_a_repeated_entry_or_a_bad_reason_is_refused_with_its_index() {
    let mut wire = v1::ReasonTrail::from(&ReasonTrail::from(vec![
        Reason::new(ReasonCode::QuotaExceeded),
        located(),
    ]));
    // The same code, level and domain again, with other text and count.
    let mut again = v1::Reason::from(&located());
    again.detail = "other words".into();
    again.count = 9;
    wire.reasons.push(again);
    assert_eq!(
        ReasonTrail::try_from(wire.clone()),
        Err(ConvertError::Duplicate {
            path: "reasons[2]".into(),
            key: "NO_NVLINK_DOMAIN_FITS at NvlinkDomain in domain 7".into(),
        })
    );
    // Another domain is another entry.
    wire.reasons[2].domain_id = Some(8);
    assert_eq!(ReasonTrail::try_from(wire.clone()).unwrap().len(), 3);

    wire.reasons[1].level = Some(0);
    assert_eq!(
        ReasonTrail::try_from(wire.clone()),
        Err(ConvertError::Unspecified {
            path: "reasons[1].level".into()
        })
    );
    // From the top of a request, the path is whole.
    let error = ReasonTrail::try_from(wire)
        .unwrap_err()
        .at("status")
        .at("workload");
    assert_eq!(error.path(), "workload.status.reasons[1].level");
}

// ---------------------------------------------------------------------
// Labels and sorted entries
// ---------------------------------------------------------------------

fn label(key: &str, value: &str) -> v1::Label {
    v1::Label {
        key: key.into(),
        value: value.into(),
    }
}

#[test]
fn labels_convert_both_ways_sorted_by_key() {
    let map: BTreeMap<String, String> = [("team", "infra"), ("cost-center", "42"), ("a", "")]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
    let wire = labels_to_proto(&map);
    let keys: Vec<&str> = wire.iter().map(|label| label.key.as_str()).collect();
    assert_eq!(keys, ["a", "cost-center", "team"]);
    assert_eq!(labels_from_proto(wire.clone(), "labels"), Ok(map));
    assert_eq!(labels_from_proto(Vec::new(), "labels"), Ok(BTreeMap::new()));
    // The encoding of a map is the same every time.
    let message = v1::ErrorDetail {
        code: 1,
        field_path: "labels".into(),
        message: String::new(),
        reasons: Vec::new(),
    };
    assert_eq!(message.encode_to_vec(), message.clone().encode_to_vec());
}

#[test]
fn labels_out_of_order_or_repeated_are_refused_at_the_entry() {
    assert_eq!(
        labels_from_proto(vec![label("b", "1"), label("a", "2")], "labels"),
        Err(ConvertError::Unsorted {
            path: "labels[1]".into()
        })
    );
    assert_eq!(
        labels_from_proto(
            vec![label("a", "1"), label("b", "2"), label("b", "3")],
            "labels"
        ),
        Err(ConvertError::Duplicate {
            path: "labels[2]".into(),
            key: "b".into()
        })
    );
    // Sorted as bytes, as a BTreeMap sorts: upper case before lower.
    assert_eq!(
        labels_from_proto(vec![label("Z", ""), label("a", "")], "labels").map(|m| m.len()),
        Ok(2)
    );
    assert!(labels_from_proto(vec![label("a", ""), label("Z", "")], "labels").is_err());
    let error = labels_from_proto(vec![label("b", ""), label("a", "")], "labels")
        .unwrap_err()
        .at("node");
    assert_eq!(error.path(), "node.labels[1]");
}

#[test]
fn sorted_unique_works_for_any_ordered_key() {
    let id = |n: &u32| *n;
    assert_eq!(sorted_unique(&[1u32, 2, 5, 9], id, "ids"), Ok(()));
    assert_eq!(sorted_unique(&[] as &[u32], id, "ids"), Ok(()));
    assert_eq!(
        sorted_unique(&[1u32, 5, 3], id, "ids"),
        Err(ConvertError::Unsorted {
            path: "ids[2]".into()
        })
    );
    assert_eq!(
        sorted_unique(&[7u32, 7], id, "ids"),
        Err(ConvertError::Duplicate {
            path: "ids[1]".into(),
            key: "7".into()
        })
    );
}

// ---------------------------------------------------------------------
// Paging and errors
// ---------------------------------------------------------------------

#[test]
fn a_page_size_of_zero_is_the_servers_default_and_at_most_a_thousand() {
    let request = |page_size| v1::PageRequest {
        page_size,
        page_token: String::new(),
    };
    assert_eq!(MAX_PAGE_SIZE, 1_000);
    assert_eq!(page_size(&request(0), 100), Ok(100));
    assert_eq!(page_size(&request(1), 100), Ok(1));
    assert_eq!(page_size(&request(1_000), 100), Ok(1_000));
    assert_eq!(
        page_size(&request(1_001), 100),
        Err(ConvertError::OutOfRange {
            path: "page_size".into(),
            value: 1_001,
            max: 1_000
        })
    );
    assert!(page_size(&request(u32::MAX), 100).is_err());
    // A default outside the bounds is brought within them.
    assert_eq!(page_size(&request(0), 0), Ok(1));
    assert_eq!(page_size(&request(0), 50_000), Ok(1_000));
}

#[test]
fn a_conversion_error_becomes_an_error_detail_at_its_path() {
    let error = ConvertError::invalid("tp", "must divide the GPUs")
        .at("shape")
        .at_index("role_sets", 2)
        .at("workload");
    let detail = v1::ErrorDetail::from(&error);
    assert_eq!(detail.code, v1::ErrorCode::InvalidArgument as i32);
    assert_eq!(detail.field_path, "workload.role_sets[2].shape.tp");
    assert_eq!(
        detail.message,
        "workload.role_sets[2].shape.tp: must divide the GPUs"
    );
    assert!(detail.reasons.is_empty());
    assert_eq!(
        grpc_code(v1::ErrorCode::try_from(detail.code).unwrap()),
        tonic::Code::InvalidArgument
    );
    // It travels: in the details of a status, as bytes.
    let decoded = v1::ErrorDetail::decode(detail.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded, detail);
    // A handler ends a conversion with `?`: the status says the same.
    let status = tonic::Status::from(error.clone());
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "workload.role_sets[2].shape.tp: must divide the GPUs"
    );
    assert_eq!(detail_from_status(&status), Some(detail));
    assert_eq!(
        detail_from_status(&tonic::Status::from(&error)),
        detail_from_status(&status)
    );
}

#[test]
fn an_error_detail_is_built_sent_and_read_back() {
    // Every code, with the gRPC code it travels under.
    let codes = [
        v1::ErrorCode::InvalidArgument,
        v1::ErrorCode::NotFound,
        v1::ErrorCode::AlreadyExists,
        v1::ErrorCode::FailedPrecondition,
        v1::ErrorCode::NotLeader,
        v1::ErrorCode::Conflict,
        v1::ErrorCode::ResourceExhausted,
        v1::ErrorCode::Internal,
    ];
    for code in codes {
        let detail = error_detail(code, "workload_id", "no such workload");
        assert_eq!(
            detail,
            v1::ErrorDetail {
                code: code as i32,
                field_path: "workload_id".into(),
                message: "no such workload".into(),
                reasons: Vec::new(),
            }
        );
        let status = status_from_detail(&detail);
        assert_eq!(status.code(), grpc_code(code), "{code:?}");
        assert_eq!(status.message(), "no such workload");
        assert_eq!(detail_from_status(&status), Some(detail));
    }
    // About the request as a whole: an empty path.
    let whole = error_detail(v1::ErrorCode::NotLeader, "", "not the leader");
    assert_eq!(whole.field_path, "");
    assert_eq!(status_from_detail(&whole).code(), tonic::Code::Unavailable);
    // Reasons ride along.
    let mut refused = error_detail(v1::ErrorCode::ResourceExhausted, "", "no room");
    refused.reasons = vec![v1::Reason::from(&located())];
    assert_eq!(
        detail_from_status(&status_from_detail(&refused)),
        Some(refused)
    );
    // A code from a newer schema travels as UNKNOWN, and is kept.
    let newer = v1::ErrorDetail {
        code: 99,
        ..error_detail(v1::ErrorCode::Internal, "", "new")
    };
    let status = status_from_detail(&newer);
    assert_eq!(status.code(), tonic::Code::Unknown);
    assert_eq!(detail_from_status(&status).unwrap().code, 99);
    // A status that is not this API's has no detail.
    assert_eq!(
        detail_from_status(&tonic::Status::not_found("elsewhere")),
        None
    );
    assert_eq!(
        detail_from_status(&tonic::Status::with_details(
            tonic::Code::Internal,
            "garbage",
            vec![0xff, 0xff, 0xff].into()
        )),
        None
    );
}

#[test]
fn the_shared_messages_derive_eq_and_hash() {
    use std::collections::HashSet;
    let mut seen = HashSet::new();
    assert!(seen.insert(v1::Reason::from(&located())));
    assert!(!seen.insert(v1::Reason::from(&located())));
    let trail = v1::ReasonTrail::from(&ReasonTrail::from(vec![located()]));
    assert!(HashSet::from([trail.clone()]).contains(&trail));
    assert_eq!(HashSet::from([label("a", "1"), label("a", "1")]).len(), 1);
}
