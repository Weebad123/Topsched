//! The contract's hygiene: what the two services promise, held together.
//!
//! The linter of `tests/schema/mod.rs` holds each element to the schema's
//! rules, one element at a time. These tests look at the API as a whole,
//! as a client meets it: that each RPC has messages no other shares, that
//! nothing is declared and never carried, that lists page the same way,
//! that only the watches stream, that what writes the store says at which
//! revision, that files import downward only, and that a name means one
//! thing wherever it appears. Each list written out here is the contract:
//! an RPC added without its place in them fails.

mod schema;

use std::collections::{BTreeMap, BTreeSet};

use prost_types::field_descriptor_proto::{Label, Type};
use prost_types::{
    DescriptorProto, FieldDescriptorProto, FileDescriptorProto, FileDescriptorSet,
    MethodDescriptorProto,
};
use schema::{api, lint, PACKAGE, WIDE_BASIS_POINTS};

const ADMIN: &str = "topsched/v1/admin.proto";
const COMMON: &str = "topsched/v1/common.proto";
const SCHEDULER: &str = "topsched/v1/scheduler.proto";
const STATE: &str = "topsched/v1/state.proto";
const TOPOLOGY: &str = "topsched/v1/topology.proto";
const WORKLOAD: &str = "topsched/v1/workload.proto";

// ---------------------------------------------------------------------
// The API, laid out for questions
// ---------------------------------------------------------------------

struct MessageInfo<'a> {
    /// Without the package: `Signal.FabricReady`.
    name: String,
    file: &'a str,
    /// Where it is in its file's descriptor, for its comment.
    path: Vec<i32>,
    descriptor: &'a DescriptorProto,
}

struct Rpc<'a> {
    service: &'a str,
    file: &'a str,
    method: &'a MethodDescriptorProto,
}

impl Rpc<'_> {
    fn name(&self) -> &str {
        self.method.name()
    }
}

struct Api<'a> {
    files: Vec<&'a FileDescriptorProto>,
    messages: Vec<MessageInfo<'a>>,
    /// Every enum, without the package, with its file.
    enums: BTreeMap<String, &'a str>,
    rpcs: Vec<Rpc<'a>>,
}

fn short(name: &str) -> &str {
    name.strip_prefix(".topsched.v1.").unwrap_or(name)
}

impl<'a> Api<'a> {
    fn of(fds: &'a FileDescriptorSet) -> Self {
        fn walk<'a>(
            scope: &str,
            file: &'a str,
            path: &[i32],
            nested_tag: i32,
            messages: &'a [DescriptorProto],
            api: &mut Api<'a>,
        ) {
            for (index, descriptor) in messages.iter().enumerate() {
                let name = format!("{scope}{}", descriptor.name());
                let mut here = path.to_vec();
                here.extend([nested_tag, index as i32]);
                for nested in &descriptor.enum_type {
                    api.enums.insert(format!("{name}.{}", nested.name()), file);
                }
                walk(
                    &format!("{name}."),
                    file,
                    &here,
                    3,
                    &descriptor.nested_type,
                    api,
                );
                api.messages.push(MessageInfo {
                    name,
                    file,
                    path: here,
                    descriptor,
                });
            }
        }
        let mut api = Api {
            files: fds
                .file
                .iter()
                .filter(|file| file.package() == PACKAGE)
                .collect(),
            messages: Vec::new(),
            enums: BTreeMap::new(),
            rpcs: Vec::new(),
        };
        for file in api.files.clone() {
            for enumeration in &file.enum_type {
                api.enums.insert(enumeration.name().to_owned(), file.name());
            }
            walk("", file.name(), &[], 4, &file.message_type, &mut api);
            for service in &file.service {
                for method in &service.method {
                    api.rpcs.push(Rpc {
                        service: service.name(),
                        file: file.name(),
                        method,
                    });
                }
            }
        }
        api
    }

    fn message(&self, name: &str) -> &MessageInfo<'a> {
        self.messages
            .iter()
            .find(|message| message.name == short(name))
            .unwrap_or_else(|| panic!("no message {name}"))
    }

    fn rpc(&self, name: &str) -> &Rpc<'a> {
        self.rpcs
            .iter()
            .find(|rpc| rpc.name() == name)
            .unwrap_or_else(|| panic!("no RPC {name}"))
    }

    fn request(&self, rpc: &Rpc<'_>) -> &MessageInfo<'a> {
        self.message(rpc.method.input_type())
    }

    fn response(&self, rpc: &Rpc<'_>) -> &MessageInfo<'a> {
        self.message(rpc.method.output_type())
    }

    fn file(&self, name: &str) -> &'a FileDescriptorProto {
        self.files
            .iter()
            .find(|file| file.name() == name)
            .unwrap_or_else(|| panic!("no file {name}"))
    }

    /// The leading comment of a message, on one line.
    fn comment(&self, message: &MessageInfo<'_>) -> String {
        self.comment_at(message.file, &message.path)
    }

    /// The leading comment of a field of a message, on one line.
    fn field_comment(&self, message: &MessageInfo<'_>, field: &str) -> String {
        let index = message
            .descriptor
            .field
            .iter()
            .position(|f| f.name() == field)
            .unwrap_or_else(|| panic!("no field {}.{field}", message.name));
        let mut path = message.path.clone();
        path.extend([2, index as i32]);
        self.comment_at(message.file, &path)
    }

    fn comment_at(&self, file: &str, path: &[i32]) -> String {
        self.file(file)
            .source_code_info
            .iter()
            .flat_map(|info| info.location.iter())
            .find(|location| location.path == path)
            .and_then(|location| location.leading_comments.clone())
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn field<'a>(message: &MessageInfo<'a>, name: &str) -> Option<&'a FieldDescriptorProto> {
    message.descriptor.field.iter().find(|f| f.name() == name)
}

/// A field's type as the schema writes it: `uint64`, `PageInfo`.
fn type_of(field: &FieldDescriptorProto) -> String {
    match field.r#type() {
        Type::Message | Type::Enum => short(field.type_name()).to_owned(),
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

// ---------------------------------------------------------------------
// The services and their files
// ---------------------------------------------------------------------

#[test]
fn each_service_has_a_file_of_its_own_named_after_it() {
    let fds = api();
    let api = Api::of(&fds);
    let services: Vec<(&str, Vec<&str>)> = api
        .files
        .iter()
        .map(|file| {
            (
                file.name(),
                file.service
                    .iter()
                    .map(|service| service.name())
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, services)| !services.is_empty())
        .collect();
    assert_eq!(
        services,
        vec![
            (ADMIN, vec!["AdminService"]),
            (SCHEDULER, vec!["SchedulerService"])
        ]
    );
    // The file of a service declares its requests and responses and what
    // only they use; the types the API shares are in the other four.
    for file in [COMMON, STATE, TOPOLOGY, WORKLOAD] {
        for message in api.messages.iter().filter(|message| message.file == file) {
            // `PageRequest` is the one shared part of a request.
            let of_an_rpc = message.name != "PageRequest"
                && (message.name.ends_with("Request") || message.name.ends_with("Response"));
            assert!(
                !of_an_rpc,
                "{} is in {file}, which has no service",
                message.name
            );
        }
    }
    assert_eq!(api.rpcs.len(), 24);
    assert_eq!(
        api.rpcs
            .iter()
            .filter(|rpc| rpc.service == "SchedulerService")
            .count(),
        11
    );
    assert_eq!(
        api.rpcs
            .iter()
            .filter(|rpc| rpc.service == "AdminService")
            .count(),
        13
    );
    // No RPC name is used twice, in one service or across the two: the
    // messages are named after the RPC alone.
    let names: BTreeSet<&str> = api.rpcs.iter().map(Rpc::name).collect();
    assert_eq!(names.len(), api.rpcs.len());
}

#[test]
fn every_rpc_has_a_request_and_a_response_no_other_rpc_and_no_message_uses() {
    let fds = api();
    let api = Api::of(&fds);
    let mut owned: BTreeMap<String, String> = BTreeMap::new();
    for rpc in &api.rpcs {
        for (message, suffix) in [
            (rpc.method.input_type(), "Request"),
            (rpc.method.output_type(), "Response"),
        ] {
            // Named after the RPC, and declared at the top of its file.
            assert_eq!(short(message), format!("{}{suffix}", rpc.name()));
            let info = api.message(message);
            assert_eq!(info.file, rpc.file, "{} is not beside its RPC", info.name);
            let before = owned.insert(info.name.clone(), rpc.name().to_owned());
            assert_eq!(before, None, "{} serves two RPCs", info.name);
        }
    }
    // Nothing is called a request or a response and is not one.
    let named: BTreeSet<String> = api
        .messages
        .iter()
        .filter(|m| m.name.ends_with("Request") || m.name.ends_with("Response"))
        // `PageRequest` is the one shared part of a request.
        .filter(|m| m.name != "PageRequest")
        .map(|m| m.name.clone())
        .collect();
    assert_eq!(named, owned.keys().cloned().collect::<BTreeSet<_>>());
    assert_eq!(owned.len(), 48);
    // A request or a response is the outermost message of a call: no
    // message holds one.
    for message in &api.messages {
        for field in &message.descriptor.field {
            assert!(
                !owned.contains_key(short(field.type_name())),
                "{}.{} holds {}",
                message.name,
                field.name(),
                short(field.type_name())
            );
        }
    }
}

#[test]
fn requests_and_responses_say_whose_they_are_and_stand_in_the_order_of_the_rpcs() {
    let fds = api();
    let api = Api::of(&fds);
    for rpc in &api.rpcs {
        let request = api.comment(api.request(rpc));
        assert!(
            request.starts_with(&format!("The request of `{}`", rpc.name())),
            "{}Request: {request:?}",
            rpc.name()
        );
        let response = api.comment(api.response(rpc));
        let opening = if rpc.method.server_streaming() {
            format!("One message of the stream `{}` returns", rpc.name())
        } else {
            format!("The response of `{}`", rpc.name())
        };
        assert!(
            response.starts_with(&opening),
            "{}Response: {response:?}",
            rpc.name()
        );
    }
    // In each file: the request, then the response, RPC after RPC, as
    // the service lists them. What only one RPC uses stands with it.
    for file in [ADMIN, SCHEDULER] {
        let declared: Vec<&str> = api
            .file(file)
            .message_type
            .iter()
            .map(|message| message.name())
            .filter(|name| name.ends_with("Request") || name.ends_with("Response"))
            .collect();
        let expected: Vec<String> = api
            .rpcs
            .iter()
            .filter(|rpc| rpc.file == file)
            .flat_map(|rpc| {
                [
                    format!("{}Request", rpc.name()),
                    format!("{}Response", rpc.name()),
                ]
            })
            .collect();
        assert_eq!(declared, expected, "{file}");
    }
}

// ---------------------------------------------------------------------
// Nothing is declared and never carried
// ---------------------------------------------------------------------

/// Types no RPC carries, and why they are in the schema all the same.
const CARRIED_BY_NO_RPC: &[(&str, &str)] = &[
    (
        "ErrorDetail",
        "travels in the details of the status of a failed call, of any RPC",
    ),
    ("ErrorCode", "the code of an ErrorDetail"),
    (
        "BackfillWindow",
        "mirrors the core's type; the request for this file names it, and no RPC returns \
         backfill windows yet",
    ),
    (
        "Placeability",
        "mirrors the core's enum; derived from a HealthRecord's state, and no RPC carries it yet",
    ),
    (
        "Nic",
        "mirrors the core's type; GetDomain returns a domain's GPUs and uplinks, and no RPC \
         returns NICs yet",
    ),
    ("Node", "mirrors the core's type; no RPC returns nodes yet"),
    (
        "Switch",
        "mirrors the core's type; no RPC returns switches yet",
    ),
];

#[test]
fn every_type_is_carried_by_an_rpc_or_listed_with_the_reason_it_is_not() {
    let fds = api();
    let api = Api::of(&fds);
    // Everything an RPC's request or response reaches, through fields.
    let mut reached: BTreeSet<String> = BTreeSet::new();
    let mut queue: Vec<String> = api
        .rpcs
        .iter()
        .flat_map(|rpc| [rpc.method.input_type(), rpc.method.output_type()])
        .map(|name| short(name).to_owned())
        .collect();
    while let Some(name) = queue.pop() {
        if !reached.insert(name.clone()) {
            continue;
        }
        if api.enums.contains_key(&name) {
            continue;
        }
        for field in &api.message(&name).descriptor.field {
            if matches!(field.r#type(), Type::Message | Type::Enum) {
                queue.push(short(field.type_name()).to_owned());
            }
        }
    }
    let declared: BTreeSet<String> = api
        .messages
        .iter()
        .map(|message| message.name.clone())
        .chain(api.enums.keys().cloned())
        .collect();
    let mut orphans: BTreeSet<String> = declared.difference(&reached).cloned().collect();
    // ErrorDetail reaches its own code and reasons.
    assert!(orphans.contains("ErrorDetail") && orphans.contains("ErrorCode"));
    let listed: BTreeSet<String> = CARRIED_BY_NO_RPC
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect();
    assert_eq!(orphans, listed, "declared, and carried by no RPC");
    for (name, reason) in CARRIED_BY_NO_RPC {
        assert!(orphans.remove(*name) && !reason.is_empty(), "{name}");
    }
    println!(
        "contract: {} RPCs carry {} of the {} messages and enums of the API; {} are listed \
         as carried by none",
        api.rpcs.len(),
        reached.len(),
        declared.len(),
        CARRIED_BY_NO_RPC.len()
    );
    assert_eq!(reached.len() + CARRIED_BY_NO_RPC.len(), declared.len());
}

#[test]
fn the_types_the_new_files_share_are_the_ones_the_older_files_declare() {
    // The services reuse the API's types: no request or response holds a
    // copy of one. A copy would be a top-level message with the fields of
    // another, name for name and type for type.
    let fds = api();
    let api = Api::of(&fds);
    let shape = |message: &MessageInfo<'_>| -> Vec<(String, i32, String, bool)> {
        message
            .descriptor
            .field
            .iter()
            .map(|f| {
                (
                    f.name().to_owned(),
                    f.number(),
                    type_of(f),
                    f.label() == Label::Repeated,
                )
            })
            .collect()
    };
    let top_level: Vec<&MessageInfo<'_>> = api
        .messages
        .iter()
        .filter(|message| !message.name.contains('.') && message.descriptor.field.len() >= 2)
        .collect();
    let mut copies = Vec::new();
    for (index, a) in top_level.iter().enumerate() {
        for b in &top_level[index + 1..] {
            if shape(a) == shape(b) {
                copies.push(format!("{} = {}", a.name, b.name));
            }
        }
    }
    assert_eq!(copies, Vec::<String>::new());

    // And the fields that carry the shared things carry the shared types.
    let expect = |message: &str, name: &str, ty: &str| {
        let info = api.message(message);
        let found = field(info, name).unwrap_or_else(|| panic!("no field {message}.{name}"));
        assert_eq!(type_of(found), ty, "{message}.{name}");
    };
    for (message, name, ty) in [
        ("SubmitWorkloadRequest", "workload", "Workload"),
        ("PreviewPlacementRequest", "workload", "Workload"),
        ("GetWorkloadResponse", "view", "WorkloadView"),
        ("ListWorkloadsResponse", "workloads", "WorkloadView"),
        ("ListWorkloadsRequest", "phases", "WorkloadPhase"),
        ("PreviewPlacementResponse", "ranks", "RankAssignment"),
        ("PreviewPlacementResponse", "score", "ScoreBreakdown"),
        ("PreviewPlacementResponse", "reasons", "ReasonTrail"),
        ("ExplainResponse", "latest", "DecisionRecord"),
        ("QueueQuotaUsage", "model", "GpuModel"),
        ("GetQueueStatusResponse", "reservations", "Reservation"),
        ("GetClusterStatusResponse", "free_gpus", "GpuModelCount"),
        ("GetClusterStatusResponse", "topology", "TopologySummary"),
        ("WatchNoticesResponse", "event", "NoticeEvent"),
        ("WatchDecisionsResponse", "record", "DecisionRecord"),
        ("BootstrapRequest", "topology", "TopologySpec"),
        ("BootstrapRequest", "tenants", "Tenant"),
        ("BootstrapRequest", "projects", "Project"),
        ("BootstrapRequest", "queues", "Queue"),
        ("BootstrapRequest", "classes", "PriorityClass"),
        ("GetTopologyRequest", "level", "TopologyLevel"),
        ("GetTopologyResponse", "summary", "TopologySummary"),
        ("GetTopologyResponse", "domains", "Domain"),
        ("GetDomainResponse", "domain", "Domain"),
        ("GetDomainResponse", "gpus", "Gpu"),
        ("GetDomainResponse", "uplinks", "Link"),
        ("GetDomainResponse", "free", "GpuModelCount"),
        ("ListAllocationsRequest", "states", "AllocationState"),
        ("ListAllocationsResponse", "allocations", "Allocation"),
        ("ListReservationsRequest", "states", "ReservationState"),
        ("ListReservationsResponse", "reservations", "Reservation"),
        ("PushSignalRequest", "signal", "Signal"),
        ("SetHealthRequest", "record", "HealthRecord"),
        ("InjectFaultRequest", "fault", "FaultSpec"),
        ("InjectFaultResponse", "applied", "HealthRecord"),
        ("FaultSpec.GpuFault", "state", "HealthState"),
        ("FaultSpec.RepairComponent", "component", "ComponentRef"),
        ("DecisionRecord", "top_reasons", "Reason"),
        ("DecisionRecord", "score", "ScoreBreakdown"),
        ("Notice.CheckpointRequested", "reason", "Reason"),
        ("Signal.AdmissionCheck", "state", "CheckState"),
        ("NoticeEvent", "notice", "Notice"),
    ] {
        expect(message, name, ty);
    }
}

// ---------------------------------------------------------------------
// Lists page, watches stream, writes say when
// ---------------------------------------------------------------------

/// The RPCs that return a list a page at a time.
const PAGED: [&str; 4] = [
    "ListWorkloads",
    "GetTopology",
    "ListAllocations",
    "ListReservations",
];

#[test]
fn every_list_pages_the_same_way_and_nothing_else_pages() {
    let fds = api();
    let api = Api::of(&fds);
    for name in PAGED {
        let rpc = api.rpc(name);
        let request = api.request(rpc);
        let page = field(request, "page").unwrap_or_else(|| panic!("{name}Request has no page"));
        assert_eq!(type_of(page), "PageRequest", "{name}Request.page");
        assert_eq!(page.label(), Label::Optional, "{name}Request.page");
        let response = api.response(rpc);
        let info = field(response, "page").unwrap_or_else(|| panic!("{name}Response has no page"));
        assert_eq!(type_of(info), "PageInfo", "{name}Response.page");
        // The page of a response comes last, after what it is a page of.
        assert_eq!(
            response.descriptor.field.last().map(|f| f.name()),
            Some("page"),
            "{name}Response"
        );
        // A page of something: a repeated message.
        assert!(
            response
                .descriptor
                .field
                .iter()
                .any(|f| f.label() == Label::Repeated && f.r#type() == Type::Message),
            "{name}Response lists nothing"
        );
        assert!(!rpc.method.server_streaming(), "{name} pages and streams");
    }
    // Every RPC called List pages; and no message outside these eight
    // holds a page.
    for rpc in &api.rpcs {
        assert_eq!(
            rpc.name().starts_with("List"),
            PAGED.contains(&rpc.name()) && rpc.name() != "GetTopology",
            "{}",
            rpc.name()
        );
    }
    let holders: BTreeSet<String> = api
        .messages
        .iter()
        .filter(|message| {
            message
                .descriptor
                .field
                .iter()
                .any(|f| matches!(type_of(f).as_str(), "PageRequest" | "PageInfo"))
        })
        .map(|message| message.name.clone())
        .collect();
    let expected: BTreeSet<String> = PAGED
        .iter()
        .flat_map(|name| [format!("{name}Request"), format!("{name}Response")])
        .collect();
    assert_eq!(holders, expected);
    // A filter of a list is a repeated enum or an optional scalar: empty
    // or absent is "all", and no filter needs a zero to mean it.
    for name in PAGED {
        let request = api.request(api.rpc(name));
        for filter in request
            .descriptor
            .field
            .iter()
            .filter(|f| f.name() != "page")
        {
            let repeated_enum = filter.label() == Label::Repeated && filter.r#type() == Type::Enum;
            assert!(
                repeated_enum || filter.proto3_optional(),
                "{name}Request.{} is a filter that cannot be left out",
                filter.name()
            );
        }
    }
}

#[test]
fn only_the_watches_stream_and_only_from_the_server() {
    let fds = api();
    let api = Api::of(&fds);
    for rpc in &api.rpcs {
        assert!(
            !rpc.method.client_streaming(),
            "{} streams from the client",
            rpc.name()
        );
        assert_eq!(
            rpc.method.server_streaming(),
            rpc.name().starts_with("Watch"),
            "{}",
            rpc.name()
        );
    }
    let watches: Vec<&str> = api
        .rpcs
        .iter()
        .filter(|rpc| rpc.method.server_streaming())
        .map(Rpc::name)
        .collect();
    assert_eq!(watches, ["WatchNotices", "WatchDecisions"]);
    for name in watches {
        let rpc = api.rpc(name);
        assert_eq!(rpc.service, "SchedulerService");
        // One message of a stream carries one thing: a single message
        // field, at number 1, so more can be said beside it later.
        let response = api.response(rpc);
        let [only] = response.descriptor.field.as_slice() else {
            panic!("{name}Response has not exactly one field");
        };
        assert_eq!(
            (only.number(), only.r#type(), only.label()),
            (1, Type::Message, Label::Optional),
            "{name}Response.{}",
            only.name()
        );
        // What narrows a watch can be left out: a watch of everything.
        for narrowing in &api.request(rpc).descriptor.field {
            assert!(
                narrowing.proto3_optional(),
                "{name}Request.{} cannot be left out",
                narrowing.name()
            );
        }
    }
    // What the two watches stream: a notice with its numbers, a decision.
    assert_eq!(
        type_of(field(api.message("WatchNoticesResponse"), "event").unwrap()),
        "NoticeEvent"
    );
    assert_eq!(
        type_of(field(api.message("WatchDecisionsResponse"), "record").unwrap()),
        "DecisionRecord"
    );
}

/// The RPCs that write the store when they succeed, each of which says
/// at which revision.
const WRITES: [&str; 6] = [
    "SubmitWorkload",
    "ResizeWorkload",
    "Bootstrap",
    "SetHealth",
    "InjectFault",
    "SetPolicy",
];

/// The RPCs that hand the scheduler something for its next cycle and
/// write nothing themselves.
const DEFERRED: [&str; 3] = ["WithdrawWorkload", "PushSignal", "TriggerCycle"];

#[test]
fn what_writes_the_store_says_at_which_revision_and_nothing_else_claims_to() {
    let fds = api();
    let api = Api::of(&fds);
    let with_revision: BTreeSet<&str> = api
        .rpcs
        .iter()
        .filter(|rpc| field(api.response(rpc), "revision").is_some())
        .map(Rpc::name)
        .collect();
    assert_eq!(with_revision, WRITES.into_iter().collect::<BTreeSet<_>>());
    for name in WRITES {
        let revision = field(api.response(api.rpc(name)), "revision").unwrap();
        assert_eq!(revision.r#type(), Type::Uint64, "{name}Response.revision");
        assert!(!revision.proto3_optional(), "{name}Response.revision");
    }
    // Every RPC is a write, a deferral or a read, by its verb.
    for rpc in &api.rpcs {
        let name = rpc.name();
        let read = ["Get", "List", "Watch", "Explain", "Preview"]
            .iter()
            .any(|verb| name.starts_with(verb));
        let kinds = [WRITES.contains(&name), DEFERRED.contains(&name), read];
        assert_eq!(
            kinds.iter().filter(|kind| **kind).count(),
            1,
            "{name} is not exactly one of a write, a deferral and a read"
        );
        // A read asks for no revision to hold: only a write can be
        // conditional.
        if read {
            assert!(
                field(api.request(rpc), "expected_revision").is_none(),
                "{name}"
            );
        }
    }
    // The one conditional write: optional, since no condition is not
    // "at revision 0".
    let conditional: Vec<String> = api
        .messages
        .iter()
        .filter(|message| field(message, "expected_revision").is_some())
        .map(|message| message.name.clone())
        .collect();
    assert_eq!(conditional, ["SetPolicyRequest"]);
    let expected = field(api.message("SetPolicyRequest"), "expected_revision").unwrap();
    assert!(expected.proto3_optional());
    assert_eq!(expected.r#type(), Type::Uint64);
    // A deferral that answers nothing says so, and why.
    for name in ["WithdrawWorkload", "PushSignal"] {
        let response = api.response(api.rpc(name));
        assert!(response.descriptor.field.is_empty(), "{name}Response");
        let comment = api.comment(response);
        assert!(
            comment.contains("Empty") && comment.contains("next cycle"),
            "{name}Response: {comment:?}"
        );
    }
}

#[test]
fn the_empty_messages_are_the_ones_with_nothing_to_say() {
    let fds = api();
    let api = Api::of(&fds);
    let empty: BTreeSet<String> = api
        .messages
        .iter()
        .filter(|message| message.descriptor.field.is_empty())
        .map(|message| message.name.clone())
        .collect();
    assert_eq!(
        empty,
        set(&[
            // Requests that ask for the one thing there is.
            "GetClusterStatusRequest",
            "GetMetricsRequest",
            "GetPolicyRequest",
            "GetTopologySpecRequest",
            "TriggerCycleRequest",
            // Responses of deferrals.
            "PushSignalResponse",
            "WithdrawWorkloadResponse",
            // The members of a oneof that mirrors a unit enum.
            "CheckState.Pending",
            "CheckState.Ready",
            "CheckState.Rejected",
            // The member of a oneof that mirrors a unit variant.
            "GpuSlice.Whole",
        ])
    );
}

// ---------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------

#[test]
fn files_import_downward_only_and_only_what_they_use() {
    let fds = api();
    let api = Api::of(&fds);
    let imports: BTreeMap<&str, Vec<&str>> = api
        .files
        .iter()
        .map(|file| {
            (
                file.name(),
                file.dependency.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        imports,
        BTreeMap::from([
            (ADMIN, vec![COMMON, STATE, TOPOLOGY, WORKLOAD]),
            (COMMON, vec![]),
            (SCHEDULER, vec![COMMON, STATE, TOPOLOGY, WORKLOAD]),
            (STATE, vec![COMMON]),
            (TOPOLOGY, vec![COMMON]),
            (WORKLOAD, vec![COMMON, TOPOLOGY]),
        ])
    );
    // The layers: a file imports only files of a lower one, so nothing
    // imports a file of a service, and the two services do not know of
    // each other.
    let layer = |file: &str| match file {
        COMMON => 0,
        STATE | TOPOLOGY => 1,
        WORKLOAD => 2,
        ADMIN | SCHEDULER => 3,
        other => panic!("{other} has no layer"),
    };
    for (file, dependencies) in &imports {
        for dependency in dependencies {
            assert!(
                layer(dependency) < layer(file),
                "{file} imports {dependency}"
            );
        }
        // Sorted, each once, none public or weak.
        let mut sorted = dependencies.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(*dependencies, sorted, "{file}");
        let descriptor = api.file(file);
        assert!(descriptor.public_dependency.is_empty(), "{file}");
        assert!(descriptor.weak_dependency.is_empty(), "{file}");
    }
    // Each import is used: by the linter's own rule, on the real files.
    let unused: Vec<String> = lint(&fds, PACKAGE)
        .iter()
        .filter(|finding| finding.rule == "IMPORT_USED")
        .map(ToString::to_string)
        .collect();
    assert_eq!(unused, Vec::<String>::new());
    // And each for something in particular: what the file names of it.
    let uses = |file: &str, dependency: &str| -> BTreeSet<String> {
        let declared_there: BTreeSet<&str> = api
            .messages
            .iter()
            .filter(|message| message.file == dependency)
            .map(|message| message.name.as_str())
            .chain(
                api.enums
                    .iter()
                    .filter(|(_, f)| **f == dependency)
                    .map(|(name, _)| name.as_str()),
            )
            .collect();
        api.messages
            .iter()
            .filter(|message| message.file == file)
            .flat_map(|message| message.descriptor.field.iter())
            .map(|f| short(f.type_name()))
            .filter(|name| declared_there.contains(name))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(uses(STATE, COMMON), set(&["Reason"]));
    assert_eq!(
        uses(SCHEDULER, COMMON),
        set(&["PageInfo", "PageRequest", "ReasonTrail"])
    );
    assert_eq!(
        uses(SCHEDULER, STATE),
        set(&[
            "DecisionRecord",
            "NoticeEvent",
            "RankAssignment",
            "Reservation",
            "ScoreBreakdown"
        ])
    );
    assert_eq!(
        uses(SCHEDULER, TOPOLOGY),
        set(&["GpuModel", "GpuModelCount", "TopologySummary"])
    );
    assert_eq!(
        uses(SCHEDULER, WORKLOAD),
        set(&["Workload", "WorkloadPhase", "WorkloadView"])
    );
    assert_eq!(
        uses(ADMIN, COMMON),
        set(&["PageInfo", "PageRequest", "TopologyLevel"])
    );
    assert_eq!(
        uses(ADMIN, STATE),
        set(&[
            "Allocation",
            "AllocationState",
            "Reservation",
            "ReservationState",
            "Signal"
        ])
    );
    assert_eq!(
        uses(ADMIN, TOPOLOGY),
        set(&[
            "ComponentRef",
            "Domain",
            "Gpu",
            "GpuModelCount",
            "HealthRecord",
            "HealthState",
            "Link",
            "TopologySpec",
            "TopologySummary"
        ])
    );
    assert_eq!(
        uses(ADMIN, WORKLOAD),
        set(&["PriorityClass", "Project", "Queue", "Tenant"])
    );
}

// ---------------------------------------------------------------------
// A name means one thing
// ---------------------------------------------------------------------

#[test]
fn an_id_of_one_name_has_one_type_wherever_it_appears() {
    let fds = api();
    let api = Api::of(&fds);
    // `workload_id` is a string in every message that has one;
    // `domain_id` a uint32; and so on for every `_id` and `_ids`.
    let mut types: BTreeMap<&str, BTreeMap<String, Vec<&str>>> = BTreeMap::new();
    for message in &api.messages {
        for f in &message.descriptor.field {
            if f.name().ends_with("_id") || f.name().ends_with("_ids") {
                types
                    .entry(f.name())
                    .or_default()
                    .entry(type_of(f))
                    .or_default()
                    .push(&message.name);
            }
        }
    }
    let split: Vec<String> = types
        .iter()
        .filter(|(_, by_type)| by_type.len() > 1)
        .map(|(name, by_type)| format!("{name}: {by_type:?}"))
        .collect();
    assert_eq!(split, Vec::<String>::new());
    // The IDs the two services pass around, by hand.
    for (name, ty) in [
        ("workload_id", "string"),
        ("allocation_id", "string"),
        ("reservation_id", "string"),
        ("queue_id", "string"),
        ("tenant_id", "string"),
        ("project_id", "string"),
        ("domain_id", "uint32"),
        ("scope_domain_id", "uint32"),
        ("gpu_id", "uint32"),
        ("gpu_ids", "uint32"),
        ("nic_id", "uint32"),
        ("link_id", "uint32"),
        ("node_id", "uint32"),
        ("plane_id", "uint32"),
        ("failed_gpu_id", "uint32"),
    ] {
        let found: Vec<&String> = types
            .get(name)
            .unwrap_or_else(|| panic!("no field is called {name}"))
            .keys()
            .collect();
        assert_eq!(found, [ty], "{name}");
    }
    // A thing is named by the same field in every request that names it.
    for (rpc, id) in [
        ("WithdrawWorkload", "workload_id"),
        ("GetWorkload", "workload_id"),
        ("ResizeWorkload", "workload_id"),
        ("Explain", "workload_id"),
        ("WatchDecisions", "workload_id"),
        ("ListAllocations", "workload_id"),
        ("ListReservations", "workload_id"),
        ("GetQueueStatus", "queue_id"),
        ("ListWorkloads", "queue_id"),
        ("GetDomain", "domain_id"),
    ] {
        assert!(
            field(api.request(api.rpc(rpc)), id).is_some(),
            "{rpc}Request names no {id}"
        );
    }
}

#[test]
fn every_oneof_is_the_kind_of_its_message_and_all_of_it() {
    let fds = api();
    let api = Api::of(&fds);
    let mut with_oneof = BTreeSet::new();
    for message in &api.messages {
        // A oneof that `optional` makes is not one.
        let real: Vec<(usize, &str)> = message
            .descriptor
            .oneof_decl
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                !message
                    .descriptor
                    .field
                    .iter()
                    .any(|f| f.oneof_index == Some(*index as i32) && f.proto3_optional())
            })
            .map(|(index, oneof)| (index, oneof.name()))
            .collect();
        let Some((index, name)) = real.first().copied() else {
            continue;
        };
        with_oneof.insert(message.name.clone());
        assert_eq!(real.len(), 1, "{} has several oneofs", message.name);
        assert_eq!(name, "kind", "{}", message.name);
        // The message is its oneof: a Rust enum that carries data, and
        // nothing beside it.
        for f in &message.descriptor.field {
            assert_eq!(
                f.oneof_index,
                Some(index as i32),
                "{}.{} stands beside the oneof",
                message.name,
                f.name()
            );
        }
        assert!(
            message.descriptor.field.len() >= 2,
            "{} has a oneof of one",
            message.name
        );
    }
    assert_eq!(
        with_oneof,
        set(&[
            "CheckState",
            "ComponentRef",
            "DomainSelector",
            "Endpoint",
            "FaultSpec",
            "GeneratorSpec",
            "GpuModel",
            "GpuSelector",
            "GpuSlice",
            "IsolationClaim",
            "Notice",
            "Signal",
            "TopologySpec",
        ])
    );
    // The variants of the four oneofs of this layer are messages of
    // their own, nested in the message they are a kind of and named as
    // the member is: `Signal.FabricReady fabric_ready`.
    for (owner, members) in [
        ("CheckState", 3),
        ("Signal", 12),
        ("Notice", 6),
        ("FaultSpec", 5),
    ] {
        let message = api.message(owner);
        assert_eq!(message.descriptor.field.len(), members, "{owner}");
        assert_eq!(message.descriptor.nested_type.len(), members, "{owner}");
        for (position, member) in message.descriptor.field.iter().enumerate() {
            let pascal: String = member
                .name()
                .split('_')
                .map(|word| {
                    let mut chars = word.chars();
                    let first = chars.next().unwrap().to_ascii_uppercase();
                    format!("{first}{}", chars.as_str())
                })
                .collect();
            assert_eq!(
                short(member.type_name()),
                format!("{owner}.{pascal}"),
                "{owner}.{}",
                member.name()
            );
            // Declared in the order of the members.
            assert_eq!(
                message.descriptor.nested_type[position].name(),
                pascal,
                "{owner}"
            );
        }
    }
    // The fault of a request has the five kinds asked for, in order.
    assert_eq!(
        api.message("FaultSpec")
            .descriptor
            .field
            .iter()
            .map(|f| (f.name(), f.number()))
            .collect::<Vec<_>>(),
        [
            ("gpu_fault", 1),
            ("link_down", 2),
            ("node_down", 3),
            ("plane_down", 4),
            ("repair_component", 5)
        ]
    );
    // The isolation claim's two kinds are numbers, both 32 bits.
    assert_eq!(
        api.message("IsolationClaim")
            .descriptor
            .field
            .iter()
            .map(|f| (f.name(), f.number(), f.r#type()))
            .collect::<Vec<_>>(),
        [
            ("ib_pkey", 1, Type::Uint32),
            ("tenant_vni", 2, Type::Uint32)
        ]
    );
}

// ---------------------------------------------------------------------
// Numbers, and the one exception
// ---------------------------------------------------------------------

#[test]
fn every_message_numbers_its_fields_from_one_in_order_within_the_one_byte_tags() {
    let fds = api();
    let api = Api::of(&fds);
    let mut fields = 0;
    for message in &api.messages {
        let numbers: Vec<i32> = message
            .descriptor
            .field
            .iter()
            .map(|f| f.number())
            .collect();
        let expected: Vec<i32> = (1..=numbers.len() as i32).collect();
        // In declaration order, with no gap: nothing was ever removed, so
        // nothing is reserved either.
        assert_eq!(numbers, expected, "{}", message.name);
        assert!(
            numbers.len() <= 15,
            "{} leaves the one-byte tags",
            message.name
        );
        assert!(
            message.descriptor.reserved_range.is_empty(),
            "{}",
            message.name
        );
        assert!(
            message.descriptor.reserved_name.is_empty(),
            "{}",
            message.name
        );
        fields += numbers.len();
    }
    for file in &api.files {
        for enumeration in &file.enum_type {
            let numbers: Vec<i32> = enumeration.value.iter().map(|v| v.number()).collect();
            let expected: Vec<i32> = (0..numbers.len() as i32).collect();
            assert_eq!(numbers, expected, "{}", enumeration.name());
        }
    }
    println!(
        "contract: {} messages, {fields} fields, {} enums in {} files",
        api.messages.len(),
        api.enums.len(),
        api.files.len()
    );
}

#[test]
fn the_one_exception_to_a_rule_is_there_is_needed_and_says_why() {
    let fds = api();
    let api = Api::of(&fds);
    assert_eq!(WIDE_BASIS_POINTS.len(), 1, "an exception is not a habit");
    for (element, reason) in WIDE_BASIS_POINTS {
        let (message, name) = element
            .strip_prefix("topsched.v1.")
            .and_then(|rest| rest.rsplit_once('.'))
            .unwrap_or_else(|| panic!("{element} is not a field of the API"));
        let info = api.message(message);
        let found = field(info, name).unwrap_or_else(|| panic!("{element} is not in the schema"));
        // Still wide: an entry for a field that went back to 32 bits is
        // an exception nothing needs.
        assert_eq!(found.r#type(), Type::Uint64, "{element}");
        assert!(name.ends_with("_bp"), "{element}");
        assert!(reason.contains("not capped"), "{element}: {reason}");
        // And the schema says so where a client reads it.
        let comment = api.field_comment(info, name);
        assert!(
            comment.contains("Not capped at 10000") && comment.contains("64 bits"),
            "{element}: {comment:?}"
        );
    }
    // Every other ratio of the API is 32 bits; the linter agrees that
    // the API, exception and all, breaks no rule.
    let wide: Vec<String> = api
        .messages
        .iter()
        .flat_map(|message| {
            message
                .descriptor
                .field
                .iter()
                .filter(|f| f.name() == "bp" || f.name().ends_with("_bp"))
                .filter(|f| f.r#type() != Type::Uint32)
                .map(move |f| format!("topsched.v1.{}.{}", message.name, f.name()))
        })
        .collect();
    assert_eq!(
        wide,
        WIDE_BASIS_POINTS
            .iter()
            .map(|(element, _)| (*element).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        lint(&fds, PACKAGE)
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        Vec::<String>::new()
    );
}

#[test]
fn the_queue_status_is_what_was_asked_for() {
    let fds = api();
    let api = Api::of(&fds);
    let fields = |message: &str| -> Vec<(String, String, bool)> {
        api.message(message)
            .descriptor
            .field
            .iter()
            .map(|f| {
                (
                    f.name().to_owned(),
                    type_of(f),
                    f.label() == Label::Repeated,
                )
            })
            .collect()
    };
    let of = |items: &[(&str, &str, bool)]| -> Vec<(String, String, bool)> {
        items
            .iter()
            .map(|(name, ty, repeated)| ((*name).to_owned(), (*ty).to_owned(), *repeated))
            .collect()
    };
    assert_eq!(
        fields("QueuedWorkload"),
        of(&[
            ("workload_id", "string", false),
            ("position", "uint32", false),
            ("effective_priority", "sint64", false),
        ])
    );
    assert_eq!(
        fields("GetQueueStatusResponse"),
        of(&[
            ("pending", "uint32", false),
            ("running", "uint32", false),
            ("standing_bp", "uint64", false),
            ("usage", "QueueQuotaUsage", true),
            ("reservations", "Reservation", true),
            ("order", "QueuedWorkload", true),
        ])
    );
    assert_eq!(
        fields("NoticeEvent"),
        of(&[
            ("cycle", "uint64", false),
            ("seq", "uint32", false),
            ("index", "uint32", false),
            ("notice", "Notice", false),
        ])
    );
    assert_eq!(
        fields("ScoreBreakdown"),
        of(&[
            ("terms", "ScoreTermValue", true),
            ("total", "uint64", false)
        ])
    );
    // The one signed field of the API: a priority can fall below zero,
    // and zigzag keeps a small negative small.
    let signed: Vec<String> = api
        .messages
        .iter()
        .flat_map(|message| {
            message
                .descriptor
                .field
                .iter()
                .filter(|f| {
                    matches!(
                        f.r#type(),
                        Type::Sint32 | Type::Sint64 | Type::Int64 | Type::Sfixed32 | Type::Sfixed64
                    )
                })
                .map(move |f| format!("{}.{} {}", message.name, f.name(), type_of(f)))
        })
        .collect();
    assert_eq!(signed, ["QueuedWorkload.effective_priority sint64"]);
}
