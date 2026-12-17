//! Precise rejections: what the conversions refuse, the variant of the
//! error they refuse it with, and the exact path of the field at fault.
//!
//! Messages are broken one field at a time, by the field's own path in
//! the schema, through the descriptor (`tests/reflect`): the path a test
//! breaks is the path the error must name.
//!
//! * The first test is exhaustive, and measured: over a generated corpus
//!   it sets every enum field to zero and to a number the schema lacks,
//!   unsets every message field and every oneof, and holds the
//!   conversions to the schema's own comments, where "Required" marks
//!   the message fields that must be there.
//! * The rest take each variant of [`ConvertError`] in turn, on messages
//!   written out by hand, at the top of a message and deep inside one.

mod reflect;
mod samples;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::OnceLock;

use prost::Message;
use prost_reflect::{DescriptorPool, Value};
use reflect::{Edit, Leaf};
use topsched_admission::queue::CheckState;
use topsched_cycle::{DecisionRecord, Notice, Signal};
use topsched_model::allocation::{Allocation, PartitionClaim};
use topsched_model::constraints::{Constraints, SparePolicy};
use topsched_model::error::ModelError;
use topsched_model::gpu::{GpuModel, GpuSpec, MigProfile};
use topsched_model::health::HealthRecord;
use topsched_model::ids::{DomainId, GpuId};
use topsched_model::reasons::{Reason, ReasonCode, ReasonTrail};
use topsched_model::reservation::Reservation;
use topsched_model::shape::{CommProfile, ParallelismShape};
use topsched_model::tenancy::{PriorityClass, Project, Queue, Tenant};
use topsched_model::topology::{Domain, Gpu, Link, Nic, Node};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload};
use topsched_placement::ScoreBreakdown;
use topsched_proto::convert::page_size;
use topsched_proto::{v1, ConvertError};
use topsched_topology::spec::TopologySpec;

use samples::{Rng, Visit};

fn pool() -> &'static DescriptorPool {
    static POOL: OnceLock<DescriptorPool> = OnceLock::new();
    POOL.get_or_init(reflect::pool)
}

// ---------------------------------------------------------------------
// A message to break
// ---------------------------------------------------------------------

/// A message that converts, as bytes, with the conversion it goes
/// through.
struct Sample {
    ty: &'static str,
    bytes: Vec<u8>,
    convert: fn(&[u8]) -> Result<(), ConvertError>,
}

fn convert<C, P>(bytes: &[u8]) -> Result<(), ConvertError>
where
    C: TryFrom<P, Error = ConvertError>,
    P: Message + Default,
{
    let message = P::decode(bytes).expect("the edited message is still a message");
    C::try_from(message).map(drop)
}

/// The message of `value`, to break.
fn sample<C, P>(ty: &'static str, value: &C) -> Sample
where
    C: TryFrom<P, Error = ConvertError>,
    P: for<'a> From<&'a C> + Message + Default,
{
    let sample = Sample {
        ty,
        bytes: P::from(value).encode_to_vec(),
        convert: convert::<C, P>,
    };
    assert_eq!((sample.convert)(&sample.bytes), Ok(()), "{ty} as it is");
    sample
}

impl Sample {
    /// What the conversion says of the message with `edits` made.
    fn with(&self, edits: &[(&str, Edit)]) -> Result<(), ConvertError> {
        (self.convert)(&reflect::edited(pool(), self.ty, &self.bytes, edits))
    }

    /// The error of the message with one edit made.
    #[track_caller]
    fn broken(&self, path: &str, edit: Edit) -> ConvertError {
        match self.with(&[(path, edit.clone())]) {
            Err(error) => error,
            Ok(()) => panic!("{} converts with {path} {edit:?}", self.ty),
        }
    }

    /// The message with one edit made is refused with exactly `expected`.
    #[track_caller]
    fn refuses(&self, path: &str, edit: Edit, expected: ConvertError) {
        assert_eq!(
            self.broken(path, edit.clone()),
            expected,
            "{} with {path} {edit:?}",
            self.ty
        );
    }

    /// The message with one edit made is refused by the core, at exactly
    /// `at`, with a core error of the kind `kind` that says `says`.
    #[track_caller]
    fn core_refuses(&self, path: &str, edit: Edit, at: &str, kind: Core, says: &str) {
        let error = self.broken(path, edit.clone());
        let about = format!("{} with {path} {edit:?}: {error}", self.ty);
        let ConvertError::Model {
            path: found,
            source,
        } = &error
        else {
            panic!("not the core's refusal: {about}");
        };
        assert_eq!(found, at, "{about}");
        assert_eq!(Core::of(source), kind, "{about}");
        assert!(source.to_string().contains(says), "{about}");
        // The message a client reads: the path, then the core's words.
        assert_eq!(
            error.to_string(),
            format!("{}: {source}", if at.is_empty() { "<message>" } else { at })
        );
    }
}

/// The kinds of the core's error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Core {
    InvalidId,
    InvalidQuantity,
    InvalidShape,
    ConstraintConflict,
    DuplicateEntry,
    Inconsistent,
}

impl Core {
    fn of(error: &ModelError) -> Self {
        match error {
            ModelError::InvalidId { .. } => Self::InvalidId,
            ModelError::InvalidQuantity { .. } => Self::InvalidQuantity,
            ModelError::InvalidShape { .. } => Self::InvalidShape,
            ModelError::ConstraintConflict { .. } => Self::ConstraintConflict,
            ModelError::DuplicateEntry { .. } => Self::DuplicateEntry,
            ModelError::Inconsistent { .. } => Self::Inconsistent,
            other => panic!("a core error no conversion makes: {other}"),
        }
    }
}

fn u32v(value: u32) -> Edit {
    Edit::Set(Value::U32(value))
}

fn u64v(value: u64) -> Edit {
    Edit::Set(Value::U64(value))
}

fn text(value: &str) -> Edit {
    Edit::Set(Value::String(value.to_owned()))
}

fn number(value: i32) -> Edit {
    Edit::Set(Value::EnumNumber(value))
}

fn missing(path: &str) -> ConvertError {
    ConvertError::missing(path)
}

fn unsorted(path: &str) -> ConvertError {
    ConvertError::Unsorted { path: path.into() }
}

fn duplicate(path: &str, key: &str) -> ConvertError {
    ConvertError::Duplicate {
        path: path.into(),
        key: key.into(),
    }
}

fn out_of_range(path: &str, value: u64, max: u64) -> ConvertError {
    ConvertError::OutOfRange {
        path: path.into(),
        value,
        max,
    }
}

// The messages written out by hand.

fn workload() -> Sample {
    sample::<Workload, v1::Workload>("Workload", &samples::full_workload())
}

fn queue() -> Sample {
    sample::<Queue, v1::Queue>("Queue", &samples::full_queue())
}

fn allocation() -> Sample {
    sample::<Allocation, v1::Allocation>("Allocation", &samples::full_allocation())
}

fn reservation() -> Sample {
    sample::<Reservation, v1::Reservation>("Reservation", &samples::full_reservation())
}

fn decision() -> Sample {
    sample::<DecisionRecord, v1::DecisionRecord>("DecisionRecord", &samples::full_decision_record())
}

fn explicit() -> Sample {
    sample::<TopologySpec, v1::TopologySpec>("TopologySpec", &samples::full_explicit_topology())
}

fn generated() -> Sample {
    sample::<TopologySpec, v1::TopologySpec>("TopologySpec", &samples::full_generated_topology())
}

fn domain() -> Sample {
    sample::<Domain, v1::Domain>("Domain", &samples::full_domain())
}

fn gpu() -> Sample {
    sample::<Gpu, v1::Gpu>("Gpu", &samples::full_gpu())
}

fn nic() -> Sample {
    sample::<Nic, v1::Nic>("Nic", &samples::full_nic())
}

fn node() -> Sample {
    sample::<Node, v1::Node>("Node", &samples::full_node())
}

fn link() -> Sample {
    sample::<Link, v1::Link>("Link", &samples::full_link())
}

fn health() -> Sample {
    sample::<HealthRecord, v1::HealthRecord>("HealthRecord", &samples::full_health_record())
}

// ---------------------------------------------------------------------
// Exhaustive: every enum, every message field, every oneof
// ---------------------------------------------------------------------

/// Messages of the covered files that the corpus does not convert, and
/// why. Their fields are not in the count.
const NOT_IN_THE_CORPUS: &[(&str, &str)] = &[
    ("WorkloadStatus", "no core type; built in topsched-api"),
    ("WorkloadView", "no core type; built in topsched-api"),
    ("TopologySummary", "built by topology_summary, never read"),
    ("LevelCount", "an entry of TopologySummary"),
    ("GpuModelCount", "an entry of TopologySummary"),
    (
        "NoticeEvent",
        "converts to a tuple; broken by hand in a_notice_event_is_refused_under_notice",
    ),
];

#[derive(Default)]
struct Samples(Vec<Sample>);

impl Visit for Samples {
    fn visit<C, P>(&mut self, ty: &'static str, value: C)
    where
        C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug + Clone + 'static,
        P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone + 'static,
    {
        self.0.push(sample::<C, P>(ty, &value));
    }
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}.{name}")
    }
}

#[test]
fn every_enum_every_message_field_and_every_oneof_is_refused_at_its_own_path() {
    let pool = pool();
    let mut corpus = Samples::default();
    for seed in [2, 0xfab1e] {
        samples::corpus(&mut Rng::new(seed), 60, &mut corpus);
    }

    // What was broken, by `(message, field)` and `(message, oneof)`.
    let mut enums: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut required: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut optional: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut oneofs: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut deepest = 0;

    for sample in &corpus.0 {
        let message = reflect::dynamic(pool, sample.ty, &sample.bytes);
        for leaf in reflect::leaves(&message) {
            match leaf {
                Leaf::Field {
                    path,
                    field,
                    element,
                } => {
                    let owner = reflect::short(field.parent_message().full_name()).to_owned();
                    let key = (owner, field.name().to_owned());
                    deepest = deepest.max(path.matches(['.', '[']).count());
                    if let Some(enumeration) = reflect::enum_of(&field) {
                        if field.is_list() && !element {
                            continue;
                        }
                        // Left unspecified.
                        sample.refuses(
                            &path,
                            number(0),
                            ConvertError::Unspecified { path: path.clone() },
                        );
                        // A number from a newer schema, and garbage.
                        let last = enumeration.values().map(|v| v.number()).max().unwrap();
                        for value in [last + 1, 4_242, -1] {
                            sample.refuses(
                                &path,
                                number(value),
                                ConvertError::UnknownEnum {
                                    path: path.clone(),
                                    value,
                                },
                            );
                        }
                        *enums.entry(key).or_default() += 1;
                    } else if reflect::message_of(&field).is_some()
                        && !field.is_list()
                        && field.containing_oneof().is_none()
                    {
                        // The schema says which message fields must be
                        // there: the conversions agree, field by field.
                        let result = sample.with(&[(&path, Edit::Clear)]);
                        if reflect::comment(&field).contains("Required") {
                            assert_eq!(
                                result,
                                Err(missing(&path)),
                                "{}: {path} is required",
                                sample.ty
                            );
                            *required.entry(key).or_default() += 1;
                        } else {
                            assert_eq!(result, Ok(()), "{}: {path} may be left out", sample.ty);
                            *optional.entry(key).or_default() += 1;
                        }
                    }
                }
                Leaf::Oneof {
                    path,
                    message: owner,
                    name,
                } => {
                    // Every member unset: nothing is chosen.
                    let descriptor = reflect::descriptor(pool, &owner);
                    let oneof = descriptor.oneofs().find(|o| o.name() == name).unwrap();
                    let members: Vec<String> =
                        oneof.fields().map(|f| join(&path, f.name())).collect();
                    let edits: Vec<(&str, Edit)> = members
                        .iter()
                        .map(|member| (member.as_str(), Edit::Clear))
                        .collect();
                    assert_eq!(name, "kind");
                    assert_eq!(
                        sample.with(&edits),
                        Err(missing(&join(&path, "kind"))),
                        "{}: the oneof of {owner} at {path:?}",
                        sample.ty
                    );
                    *oneofs.entry((owner, name)).or_default() += 1;
                }
            }
        }
    }

    // --- Measured against the schema: every enum field, every singular
    // message field and every oneof of every message the corpus converts
    // was broken, each at least once.
    let excluded: BTreeSet<&str> = NOT_IN_THE_CORPUS.iter().map(|(name, _)| *name).collect();
    let mut all_enums = BTreeSet::new();
    let mut all_required = BTreeSet::new();
    let mut all_optional = BTreeSet::new();
    let mut all_oneofs = BTreeSet::new();
    for message in pool.all_messages() {
        let name = reflect::short(message.full_name()).to_owned();
        let file = message.parent_file();
        let covered = [
            "topsched/v1/state.proto",
            "topsched/v1/topology.proto",
            "topsched/v1/workload.proto",
        ]
        .contains(&file.name())
            || ["Reason", "ReasonTrail"].contains(&name.as_str());
        if !covered || excluded.contains(name.as_str()) {
            continue;
        }
        for field in message.fields() {
            let key = (name.clone(), field.name().to_owned());
            if reflect::enum_of(&field).is_some() {
                all_enums.insert(key);
            } else if reflect::message_of(&field).is_some()
                && !field.is_list()
                && field.containing_oneof().is_none()
            {
                if reflect::comment(&field).contains("Required") {
                    all_required.insert(key);
                } else {
                    all_optional.insert(key);
                }
            }
        }
        for oneof in message.oneofs().filter(|oneof| !oneof.is_synthetic()) {
            all_oneofs.insert((name.clone(), oneof.name().to_owned()));
        }
    }
    let keys = |map: &BTreeMap<(String, String), usize>| -> BTreeSet<(String, String)> {
        map.keys().cloned().collect()
    };
    assert_eq!(keys(&enums), all_enums, "enum fields broken");
    assert_eq!(keys(&required), all_required, "required fields unset");
    assert_eq!(keys(&optional), all_optional, "optional fields unset");
    assert_eq!(keys(&oneofs), all_oneofs, "oneofs unset");
    // The numbers, so that a schema that grows is seen to be covered.
    assert_eq!(all_enums.len(), 22, "{all_enums:#?}");
    assert_eq!(all_required.len(), 12, "{all_required:#?}");
    assert_eq!(all_optional.len(), 15, "{all_optional:#?}");
    assert_eq!(all_oneofs.len(), 12, "{all_oneofs:#?}");
    // Deep inside, not only at the top.
    assert!(deepest >= 5, "the deepest path broken has {deepest} steps");
    let total = |map: &BTreeMap<(String, String), usize>| map.values().sum::<usize>();
    println!(
        "rejections: {} messages; {} enum fields broken {} times, four ways each; {} required \
         message fields unset {} times; {} optional ones {} times; {} oneofs unset {} times; \
         every error at the exact path, the deepest {deepest} steps down",
        corpus.0.len(),
        enums.len(),
        total(&enums),
        required.len(),
        total(&required),
        optional.len(),
        total(&optional),
        oneofs.len(),
        total(&oneofs),
    );
}

// ---------------------------------------------------------------------
// Missing
// ---------------------------------------------------------------------

#[test]
fn missing_names_the_field_that_is_not_there() {
    // A message field, at the top and deep inside.
    workload().refuses("constraints", Edit::Clear, missing("constraints"));
    workload().refuses("constraints.gpu", Edit::Clear, missing("constraints.gpu"));
    workload().refuses(
        "constraints.slice",
        Edit::Clear,
        missing("constraints.slice"),
    );
    gpu().refuses("spec", Edit::Clear, missing("spec"));
    gpu().refuses("spec.model", Edit::Clear, missing("spec.model"));
    link().refuses("a", Edit::Clear, missing("a"));
    link().refuses("b", Edit::Clear, missing("b"));
    health().refuses("component", Edit::Clear, missing("component"));
    queue().refuses("quota[1].model", Edit::Clear, missing("quota[1].model"));
    explicit().refuses(
        "explicit.gpus[1].spec",
        Edit::Clear,
        missing("explicit.gpus[1].spec"),
    );
    explicit().refuses(
        "explicit.gpus[0].spec.model",
        Edit::Clear,
        missing("explicit.gpus[0].spec.model"),
    );
    generated().refuses(
        "generated.nvl72_su.gpu.model",
        Edit::Clear,
        missing("generated.nvl72_su.gpu.model"),
    );

    // A oneof with nothing chosen is `kind`, under the field that holds
    // it.
    let empty = |ty: &str| Edit::Set(Value::Message(reflect::dynamic(pool(), ty, &[])));
    workload().refuses(
        "constraints.gpu",
        empty("GpuSelector"),
        missing("constraints.gpu.kind"),
    );
    workload().refuses(
        "constraints.slice",
        empty("GpuSlice"),
        missing("constraints.slice.kind"),
    );
    workload().refuses(
        "constraints.require_domains[1]",
        empty("DomainSelector"),
        missing("constraints.require_domains[1].kind"),
    );
    workload().refuses(
        "preferences.preferred_domains[0]",
        empty("DomainSelector"),
        missing("preferences.preferred_domains[0].kind"),
    );
    workload().refuses(
        "constraints.gpu.any_of.models[1]",
        empty("GpuModel"),
        missing("constraints.gpu.any_of.models[1].kind"),
    );
    link().refuses("b", empty("Endpoint"), missing("b.kind"));
    health().refuses(
        "component",
        empty("ComponentRef"),
        missing("component.kind"),
    );
    allocation().refuses(
        "isolation",
        empty("IsolationClaim"),
        missing("isolation.kind"),
    );
    queue().refuses(
        "quota[0].model",
        empty("GpuModel"),
        missing("quota[0].model.kind"),
    );
    let spec = sample::<TopologySpec, v1::TopologySpec>(
        "TopologySpec",
        &samples::full_generated_topology(),
    );
    spec.refuses(
        "generated",
        empty("GeneratorSpec"),
        missing("generated.kind"),
    );
    // The whole message empty: the oneof of the message itself.
    assert_eq!(
        TopologySpec::try_from(v1::TopologySpec::default()),
        Err(missing("kind"))
    );
    assert_eq!(
        GpuModel::try_from(v1::GpuModel::default()),
        Err(missing("kind"))
    );
    assert_eq!(
        CheckState::try_from(v1::CheckState::default()),
        Err(missing("kind"))
    );
    assert_eq!(
        Signal::try_from(v1::Signal::default()),
        Err(missing("kind"))
    );
    assert_eq!(
        Notice::try_from(v1::Notice::default()),
        Err(missing("kind"))
    );

    // A pair of which one half is there and the other is not.
    workload().refuses("spares.per_gpus", Edit::Clear, missing("spares.per_gpus"));
    workload().refuses(
        "spares.spares_per",
        Edit::Clear,
        missing("spares.spares_per"),
    );
    assert_eq!(
        SparePolicy::try_from(v1::SparePolicy {
            spares_per: Some(1),
            per_gpus: None
        }),
        Err(missing("per_gpus"))
    );
    assert_eq!(
        SparePolicy::try_from(v1::SparePolicy {
            spares_per: None,
            per_gpus: Some(64)
        }),
        Err(missing("spares_per"))
    );

    // A message that is all defaults is missing its first required part,
    // and says which.
    assert_eq!(
        GpuSpec::try_from(v1::GpuSpec::default()),
        Err(missing("model"))
    );
    assert_eq!(Gpu::try_from(v1::Gpu::default()), Err(missing("spec")));
    assert_eq!(Link::try_from(v1::Link::default()), Err(missing("a")));
    assert_eq!(
        HealthRecord::try_from(v1::HealthRecord::default()),
        Err(missing("component"))
    );
    assert_eq!(
        Constraints::try_from(v1::Constraints::default()),
        Err(missing("gpu"))
    );
}

#[test]
fn a_signal_or_a_notice_is_refused_under_its_own_name() {
    // Every kind of signal: the ID it carries, broken, is named under
    // the kind.
    let mut rng = Rng::new(5);
    let mut members = Vec::new();
    for kind in 0..samples::SIGNAL_KINDS {
        let signal = sample::<Signal, v1::Signal>("Signal", &samples::signal_of(&mut rng, kind));
        let message = reflect::dynamic(pool(), "Signal", &signal.bytes);
        let (member, inner) = message.fields().next().expect("a signal of some kind");
        let id = inner.as_message().unwrap().fields().next().unwrap().0;
        let path = format!("{}.{}", member.name(), id.name());
        signal.core_refuses(
            &path,
            text("Not A Name"),
            &path,
            Core::InvalidId,
            "Not A Name",
        );
        signal.core_refuses(&path, text(""), &path, Core::InvalidId, "must not be empty");
        members.push(path);
    }
    assert_eq!(
        members,
        [
            "fabric_ready.allocation_id",
            "fabric_failed.allocation_id",
            "bound.allocation_id",
            "bind_failed.allocation_id",
            "started.allocation_id",
            "job_finished.workload_id",
            "release_confirmed.allocation_id",
            "checkpoint_ack.workload_id",
            "withdraw.workload_id",
            "admission_check.workload_id",
            "spare_swap.allocation_id",
            "scale_replicas.workload_id",
        ]
    );
    // The check state of an admission check: missing, and not chosen.
    let check = sample::<Signal, v1::Signal>("Signal", &samples::signal_of(&mut rng, 9));
    check.refuses(
        "admission_check.state",
        Edit::Clear,
        missing("admission_check.state"),
    );
    check.refuses(
        "admission_check.state",
        Edit::Set(Value::Message(reflect::dynamic(pool(), "CheckState", &[]))),
        missing("admission_check.state.kind"),
    );

    // The notices: every ID of every kind.
    fn id<T: std::str::FromStr>(name: &str) -> T
    where
        T::Err: fmt::Debug,
    {
        name.parse().unwrap()
    }
    let notices = [
        (
            Notice::CheckpointRequested {
                workload: id("batch-9"),
                deadline: samples::at(samples::NOW),
                reason: samples::full_reason(),
            },
            vec!["checkpoint_requested.workload_id"],
        ),
        (
            Notice::PreemptRequested {
                victim: id("batch-9"),
                allocation: id("alloc-7"),
                requester: id("train-llm"),
                deadline: samples::at(samples::NOW),
            },
            vec![
                "preempt_requested.victim_id",
                "preempt_requested.allocation_id",
                "preempt_requested.requester_id",
            ],
        ),
        (
            Notice::ReleaseRequested {
                allocation: id("alloc-7"),
            },
            vec!["release_requested.allocation_id"],
        ),
        (
            Notice::RebindRequired {
                allocation: id("alloc-7"),
                added: vec![GpuId::new(9)],
                removed: vec![GpuId::new(7)],
            },
            vec!["rebind_required.allocation_id"],
        ),
        (
            Notice::ReservationCreated(id("resv-3")),
            vec!["reservation_created.reservation_id"],
        ),
    ];
    for (notice, ids) in notices {
        let notice = sample::<Notice, v1::Notice>("Notice", &notice);
        for path in ids {
            notice.core_refuses(path, text("UPPER"), path, Core::InvalidId, "UPPER");
        }
    }
    // The reason of a checkpoint request, missing and broken.
    let checkpoint = sample::<Notice, v1::Notice>(
        "Notice",
        &Notice::CheckpointRequested {
            workload: id("batch-9"),
            deadline: samples::at(samples::NOW),
            reason: samples::full_reason(),
        },
    );
    checkpoint.refuses(
        "checkpoint_requested.reason",
        Edit::Clear,
        missing("checkpoint_requested.reason"),
    );
    checkpoint.refuses(
        "checkpoint_requested.reason.code",
        number(0),
        ConvertError::Unspecified {
            path: "checkpoint_requested.reason.code".into(),
        },
    );
    checkpoint.refuses(
        "checkpoint_requested.reason.level",
        number(77),
        ConvertError::UnknownEnum {
            path: "checkpoint_requested.reason.level".into(),
            value: 77,
        },
    );
}

#[test]
fn a_notice_event_is_refused_under_notice() {
    let notice = Notice::PreemptRequested {
        victim: "batch-9".parse().unwrap(),
        allocation: "alloc-7".parse().unwrap(),
        requester: "train-llm".parse().unwrap(),
        deadline: samples::at(samples::NOW),
    };
    let event = v1::NoticeEvent::from((7, 1, 2, &notice));
    type Event = (u64, u32, u32, Notice);
    assert_eq!(Event::try_from(event.clone()), Ok((7, 1, 2, notice)));
    // No notice.
    assert_eq!(
        Event::try_from(v1::NoticeEvent {
            notice: None,
            ..event.clone()
        }),
        Err(missing("notice"))
    );
    // A notice of no kind.
    assert_eq!(
        Event::try_from(v1::NoticeEvent {
            notice: Some(v1::Notice::default()),
            ..event.clone()
        }),
        Err(missing("notice.kind"))
    );
    // A notice with something wrong inside.
    let mut broken = event;
    let Some(v1::notice::Kind::PreemptRequested(inner)) = &mut broken.notice.as_mut().unwrap().kind
    else {
        unreachable!()
    };
    inner.requester_id = "-x".into();
    let error = Event::try_from(broken).unwrap_err();
    assert_eq!(error.path(), "notice.preempt_requested.requester_id");
    assert!(matches!(
        error,
        ConvertError::Model {
            source: ModelError::InvalidId { .. },
            ..
        }
    ));
}

// ---------------------------------------------------------------------
// Unknown and unspecified enums
// ---------------------------------------------------------------------

#[test]
fn an_enum_is_refused_at_its_field_however_deep() {
    let unspecified = |path: &str| ConvertError::Unspecified { path: path.into() };
    let unknown = |path: &str, value| ConvertError::UnknownEnum {
        path: path.into(),
        value,
    };
    // The paths a client would have to find, written out.
    let w = workload();
    for path in [
        "kind",
        "role_sets[0].comm.entries[1].dim",
        "role_sets[1].comm.entries[0].collective",
        "constraints.gpu.any_of.models[1].known",
        "constraints.require_domains[1].by_label.level",
        "constraints.isolation",
        "constraints.spread_across",
        "preferences.bias",
        "preferences.preferred_domains[1].by_label.level",
    ] {
        w.refuses(path, number(0), unspecified(path));
        w.refuses(path, number(99), unknown(path, 99));
        w.refuses(path, number(-3), unknown(path, -3));
    }
    let e = explicit();
    for path in [
        "explicit.domains[1].level",
        "explicit.gpus[1].spec.model.known",
        "explicit.switches[0].role",
        "explicit.links[0].kind",
    ] {
        e.refuses(path, number(0), unspecified(path));
        e.refuses(path, number(31), unknown(path, 31));
    }
    let g = generated();
    for path in [
        "generated.nvl72_su.gpu.model.known",
        "generated.nvl72_su.fabric.link_kind",
    ] {
        g.refuses(path, number(0), unspecified(path));
        g.refuses(path, number(6), unknown(path, 6));
    }
    let d = decision();
    for path in [
        "kind",
        "score.terms[1].term",
        "top_reasons[0].code",
        "top_reasons[0].level",
    ] {
        d.refuses(path, number(0), unspecified(path));
        d.refuses(path, number(1_000), unknown(path, 1_000));
    }
    allocation().refuses("state", number(0), unspecified("state"));
    allocation().refuses("state", number(8), unknown("state", 8));
    reservation().refuses("state", number(0), unspecified("state"));
    reservation().refuses("state", number(5), unknown("state", 5));
    health().refuses("state", number(0), unspecified("state"));
    health().refuses("state", number(7), unknown("state", 7));
    domain().refuses("level", number(9), unknown("level", 9));
    link().refuses("kind", number(5), unknown("kind", 5));
    queue().refuses(
        "quota[1].model.known",
        number(6),
        unknown("quota[1].model.known", 6),
    );

    // An optional enum that is left out is fine; present, it must be a
    // value.
    assert_eq!(
        w.with(&[("constraints.spread_across", Edit::Clear)]),
        Ok(())
    );
    assert_eq!(d.with(&[("top_reasons[0].level", Edit::Clear)]), Ok(()));
    assert_eq!(
        g.with(&[("generated.nvl72_su.fabric.link_kind", Edit::Clear)]),
        Ok(())
    );
    // Two broken at once: the first in the order the conversion reads
    // them is the one reported, the same every time.
    for _ in 0..3 {
        assert_eq!(
            w.with(&[("preferences.bias", number(0)), ("kind", number(0))]),
            Err(unspecified("kind"))
        );
    }
}

// ---------------------------------------------------------------------
// Unsorted
// ---------------------------------------------------------------------

#[test]
fn unsorted_names_the_first_entry_out_of_place() {
    // Every list the schema calls sorted, with its first two entries
    // swapped: the second is the one out of place.
    let cases: Vec<(Sample, Vec<&str>)> = vec![
        (domain(), vec!["labels"]),
        (explicit(), vec!["explicit.domains[1].labels"]),
        (node(), vec!["gpu_ids", "nic_ids"]),
        (health(), vec!["reasons"]),
        (
            workload(),
            vec![
                "role_sets[0].comm.entries",
                "role_sets[1].comm.entries",
                "constraints.gpu.any_of.models",
                "constraints.require_domains",
                "constraints.forbid_domains",
            ],
        ),
        (queue(), vec!["quota", "allowed_priority_classes"]),
        (
            allocation(),
            vec![
                "ranks",
                "partitions",
                "partitions[0].gpu_ids",
                "partitions[1].gpu_ids",
                "bandwidth",
                "spares",
            ],
        ),
        (reservation(), vec!["claims"]),
        (decision(), vec!["score.terms"]),
        (
            sample::<PartitionClaim, v1::PartitionClaim>(
                "PartitionClaim",
                &samples::full_allocation().partitions()[0],
            ),
            vec!["gpu_ids"],
        ),
        (
            sample::<CommProfile, v1::CommProfile>("CommProfile", &samples::full_comm()),
            vec!["entries"],
        ),
        (
            sample::<ScoreBreakdown, v1::ScoreBreakdown>("ScoreBreakdown", &samples::full_score()),
            vec!["terms"],
        ),
        (
            sample::<Constraints, v1::Constraints>("Constraints", &samples::full_constraints()),
            vec!["require_domains", "forbid_domains"],
        ),
    ];
    let mut lists = 0;
    for (sample, paths) in &cases {
        for path in paths {
            sample.refuses(path, Edit::Swap(0, 1), unsorted(&format!("{path}[1]")));
            lists += 1;
        }
    }
    assert_eq!(lists, 25);

    // Further along a longer list: the first entry out of place, not the
    // last.
    let ranks = allocation();
    ranks.refuses("ranks", Edit::Swap(2, 3), unsorted("ranks[3]"));
    ranks.refuses("ranks", Edit::Swap(1, 2), unsorted("ranks[2]"));
    // Rank 3 first: rank 1, right after it, is the first out of place.
    ranks.refuses("ranks", Edit::Swap(0, 3), unsorted("ranks[1]"));
    // A list of selectors: every ID before every label.
    workload().refuses(
        "constraints.require_domains",
        Edit::Swap(0, 1),
        unsorted("constraints.require_domains[1]"),
    );
    // What is not sorted is not refused for its order: the preferred
    // domains, the role sets, the notes, the top reasons.
    assert_eq!(
        workload().with(&[("preferences.preferred_domains", Edit::Swap(0, 1))]),
        Ok(())
    );
    assert_eq!(
        decision().with(&[("top_reasons", Edit::Swap(0, 1))]),
        Ok(())
    );
    // Role sets keep the order submitted; each must still fit its shape.
    assert_eq!(workload().with(&[("role_sets", Edit::Swap(0, 1))]), Ok(()));
}

// ---------------------------------------------------------------------
// Duplicate
// ---------------------------------------------------------------------

#[test]
fn duplicate_names_the_second_entry_and_its_key() {
    // Every list of unique keys, with its first entry there twice.
    let cases: Vec<(Sample, Vec<(&str, &str)>)> = vec![
        (domain(), vec![("labels", "rack")]),
        (explicit(), vec![("explicit.domains[1].labels", "rack")]),
        (node(), vec![("gpu_ids", "7"), ("nic_ids", "2")]),
        (health(), vec![("reasons", "ecc errors")]),
        (
            workload(),
            vec![
                ("role_sets[0].comm.entries", "PARALLEL_DIM_TENSOR"),
                ("constraints.gpu.any_of.models", "h100-sxm"),
                ("constraints.require_domains", "domain/4"),
                ("constraints.forbid_domains", "domain/8"),
            ],
        ),
        (
            queue(),
            vec![("quota", "h100-sxm"), ("allowed_priority_classes", "high")],
        ),
        (
            allocation(),
            vec![
                ("ranks", "0"),
                ("partitions", "4"),
                ("partitions[1].gpu_ids", "16"),
                ("bandwidth", "4"),
                ("spares", "20"),
            ],
        ),
        (reservation(), vec![("claims", "4")]),
        (decision(), vec![("score.terms", "SCORE_TERM_HOPS")]),
    ];
    let mut lists = 0;
    for (sample, paths) in &cases {
        for (path, key) in paths {
            sample.refuses(path, Edit::Repeat(0), duplicate(&format!("{path}[1]"), key));
            lists += 1;
        }
    }
    assert_eq!(lists, 18);

    // Not the first entry: the second of the pair, wherever it is.
    allocation().refuses("spares", Edit::Repeat(1), duplicate("spares[2]", "21"));
    workload().refuses(
        "constraints.require_domains",
        Edit::Repeat(1),
        duplicate("constraints.require_domains[2]", "Leaf[rack=r12]"),
    );
    queue().refuses("quota", Edit::Repeat(1), duplicate("quota[2]", "b200"));
    // A model the core does not know by name is keyed by its name.
    let other = v1::GpuModel::from(&GpuModel::other("mi300x").unwrap());
    let other = Value::Message(reflect::dynamic(pool(), "GpuModel", &other.encode_to_vec()));
    assert_eq!(
        workload().with(&[
            ("constraints.gpu.any_of.models", Edit::Push(other.clone())),
            ("constraints.gpu.any_of.models", Edit::Push(other)),
        ]),
        Err(duplicate(
            "constraints.gpu.any_of.models[3]",
            "other:mi300x"
        ))
    );

    // Two role sets of one name: the second, by its name.
    workload().refuses(
        "role_sets[1].name",
        text("worker"),
        duplicate("role_sets[1].name", "worker"),
    );
    // A trail with one obstacle twice: by what makes two reasons one.
    let trail = sample::<ReasonTrail, v1::ReasonTrail>(
        "ReasonTrail",
        &ReasonTrail::from(vec![
            Reason::new(ReasonCode::QuotaExceeded),
            samples::full_reason(),
        ]),
    );
    trail.refuses(
        "reasons",
        Edit::Repeat(1),
        duplicate(
            "reasons[2]",
            "NO_NVLINK_DOMAIN_FITS at NvlinkDomain in domain 4",
        ),
    );
    trail.refuses(
        "reasons",
        Edit::Repeat(0),
        duplicate("reasons[1]", "QUOTA_EXCEEDED"),
    );
    // The detail and the count are not part of the key: still the same
    // obstacle.
    assert_eq!(
        trail.with(&[
            ("reasons", Edit::Repeat(1)),
            ("reasons[2].detail", text("another story")),
            ("reasons[2].count", u32v(9)),
        ]),
        Err(duplicate(
            "reasons[2]",
            "NO_NVLINK_DOMAIN_FITS at NvlinkDomain in domain 4"
        ))
    );
    // Another domain is another obstacle.
    assert_eq!(
        trail.with(&[
            ("reasons", Edit::Repeat(1)),
            ("reasons[2].domain_id", u32v(5)),
        ]),
        Ok(())
    );
}

// ---------------------------------------------------------------------
// Out of range
// ---------------------------------------------------------------------

#[test]
fn out_of_range_names_the_field_the_number_and_the_most() {
    // Every field wider on the wire than in the core: the last number
    // that fits, the first that does not, and the widest there is.
    let cases: Vec<(Sample, &str, u32)> = vec![
        (gpu(), "numa_node", 255),
        (nic(), "numa_node", 255),
        (nic(), "rail_id", 65_535),
        (explicit(), "explicit.gpus[1].numa_node", 255),
        (explicit(), "explicit.nics[0].numa_node", 255),
        (explicit(), "explicit.nics[0].rail", 65_535),
        (health(), "risk", 1_000),
        (allocation(), "isolation.ib_pkey", 65_535),
        (workload(), "constraints.slice.mig.compute_slices", 7),
        (
            sample::<MigProfile, v1::MigProfile>(
                "MigProfile",
                &MigProfile::new("1g.10gb", 1, 10_240).unwrap(),
            ),
            "compute_slices",
            7,
        ),
    ];
    for (sample, path, max) in &cases {
        assert_eq!(sample.with(&[(path, u32v(*max))]), Ok(()), "{path}");
        for value in [max + 1, max * 2 + 1, u32::MAX] {
            sample.refuses(
                path,
                u32v(value),
                out_of_range(path, u64::from(value), u64::from(*max)),
            );
        }
    }
    assert_eq!(cases.len(), 10);
    // The message says all three.
    assert_eq!(
        nic().broken("rail_id", u32v(65_536)).to_string(),
        "rail_id: 65536 is out of range; the most is 65535"
    );

    // A page.
    let page = |page_size| v1::PageRequest {
        page_size,
        page_token: String::new(),
    };
    assert_eq!(page_size(&page(1_000), 50), Ok(1_000));
    assert_eq!(
        page_size(&page(1_001), 50),
        Err(out_of_range("page_size", 1_001, 1_000))
    );
    assert_eq!(
        page_size(&page(u32::MAX), 50),
        Err(out_of_range("page_size", u64::from(u32::MAX), 1_000))
    );
}

// ---------------------------------------------------------------------
// Invalid
// ---------------------------------------------------------------------

#[test]
fn invalid_says_what_rule_of_the_cycle_a_record_breaks() {
    // A pending decision with no reason: the cycle's own rule, in the
    // cycle's own words.
    let mut record = samples::full_decision_record();
    record.top_reasons.clear();
    let rule = "the pending record of workload train-llm carries no reason".to_owned();
    // The core says so itself, under its own heading.
    assert_eq!(
        record.validate().unwrap_err().to_string(),
        format!("inconsistent inputs: {rule}")
    );
    decision().refuses(
        "top_reasons",
        Edit::Empty,
        ConvertError::Invalid {
            path: "top_reasons".into(),
            reason: rule.clone(),
        },
    );
    assert_eq!(
        decision().broken("top_reasons", Edit::Empty).to_string(),
        format!("top_reasons: {rule}")
    );
    // The same of a rejected and of a reserved one; a placed one needs
    // none.
    for (kind, needs) in [
        (v1::DecisionKind::Rejected, true),
        (v1::DecisionKind::Reserved, true),
        (v1::DecisionKind::Placed, false),
        (v1::DecisionKind::Released, false),
    ] {
        let result =
            decision().with(&[("kind", number(kind as i32)), ("top_reasons", Edit::Empty)]);
        match (needs, result) {
            (false, Ok(())) => {}
            (true, Err(ConvertError::Invalid { path, reason })) => {
                assert_eq!(path, "top_reasons");
                assert!(reason.contains("carries no reason"), "{reason}");
            }
            (_, other) => panic!("{kind:?}: {other:?}"),
        }
    }

    // More reasons than a record carries: five are fine, six are not.
    let reason = |domain: u32| {
        let reason = Reason::new(ReasonCode::HealthExcluded).in_domain(DomainId::new(domain));
        Edit::Push(Value::Message(reflect::dynamic(
            pool(),
            "Reason",
            &v1::Reason::from(&reason).encode_to_vec(),
        )))
    };
    let five = [
        ("top_reasons", reason(1)),
        ("top_reasons", reason(2)),
        ("top_reasons", reason(3)),
    ];
    assert_eq!(decision().with(&five), Ok(()));
    let mut six = five.to_vec();
    six.push(("top_reasons", reason(4)));
    let error = decision().with(&six).unwrap_err();
    let ConvertError::Invalid { path, reason } = &error else {
        panic!("{error:?}");
    };
    assert_eq!(path, "top_reasons");
    assert!(reason.contains("6 reasons; the most is 5"), "{reason}");
}

// ---------------------------------------------------------------------
// Model: what the core's constructors refuse, at the field they name
// ---------------------------------------------------------------------

#[test]
fn a_name_the_core_refuses_is_at_its_field() {
    use Core::InvalidId;
    // Every name ID of every message, with a name that is none.
    let cases: Vec<(Sample, Vec<&str>)> = vec![
        (
            workload(),
            vec![
                "id",
                "tenant_id",
                "project_id",
                "queue_id",
                "priority_class",
            ],
        ),
        (
            queue(),
            vec![
                "id",
                "tenant_id",
                "project_id",
                "allowed_priority_classes[0]",
                "allowed_priority_classes[1]",
                "cohort",
            ],
        ),
        (allocation(), vec!["id", "workload_id"]),
        (reservation(), vec!["id", "workload_id"]),
        (decision(), vec!["workload_id"]),
        (
            sample::<Tenant, v1::Tenant>(
                "Tenant",
                &Tenant {
                    id: "acme".parse().unwrap(),
                    display_name: "ACME".into(),
                },
            ),
            vec!["id"],
        ),
        (
            sample::<Project, v1::Project>(
                "Project",
                &Project {
                    id: "research".parse().unwrap(),
                    tenant: "acme".parse().unwrap(),
                },
            ),
            vec!["id", "tenant_id"],
        ),
        (
            sample::<PriorityClass, v1::PriorityClass>(
                "PriorityClass",
                &PriorityClass {
                    name: "high".parse().unwrap(),
                    value: 1,
                    preemptible: false,
                    can_preempt: true,
                },
            ),
            vec!["name"],
        ),
    ];
    let long = "x".repeat(64);
    let mut names = 0;
    for (sample, paths) in &cases {
        for path in paths {
            sample.core_refuses(path, text(""), path, InvalidId, "must not be empty");
            sample.core_refuses(path, text("Upper"), path, InvalidId, "lowercase");
            sample.core_refuses(path, text("-edge"), path, InvalidId, "start and end");
            sample.core_refuses(path, text(&long), path, InvalidId, "at most 63");
            // The longest name there is fits. (Among the sorted classes,
            // one that sorts where the name it replaces did.)
            let longest = match *path {
                "allowed_priority_classes[0]" => "a".repeat(63),
                _ => long[1..].to_owned(),
            };
            assert_eq!(sample.with(&[(path, text(&longest))]), Ok(()), "{path}");
            names += 1;
        }
    }
    assert_eq!(names, 20);

    // Names that are not IDs: a role set, a MIG profile, a model the
    // core does not know.
    let w = workload();
    w.core_refuses(
        "role_sets[1].name",
        text("PS"),
        "role_sets[1].name",
        InvalidId,
        "role set",
    );
    w.core_refuses(
        "constraints.slice.mig.name",
        text("1G 10GB"),
        "constraints.slice.mig.name",
        InvalidId,
        "MigProfile",
    );
    let model = |name: &str| {
        Edit::Set(Value::Message(reflect::dynamic(
            pool(),
            "GpuModel",
            &v1::GpuModel {
                kind: Some(v1::gpu_model::Kind::Other(name.into())),
            }
            .encode_to_vec(),
        )))
    };
    gpu().core_refuses(
        "spec.model",
        model("MI300X"),
        "spec.model.other",
        InvalidId,
        "GpuModel",
    );
    gpu().core_refuses(
        "spec.model",
        model(""),
        "spec.model.other",
        InvalidId,
        "must not be empty",
    );
    gpu().core_refuses(
        "spec.model",
        model(&"m".repeat(33)),
        "spec.model.other",
        InvalidId,
        "at most 32",
    );
    assert_eq!(
        gpu().with(&[("spec.model", model(&"m".repeat(32)))]),
        Ok(())
    );
    queue().core_refuses(
        "quota[1].model",
        model("no spaces"),
        "quota[1].model.other",
        InvalidId,
        "GpuModel",
    );
    // What is free text stays free.
    assert_eq!(
        sample::<Tenant, v1::Tenant>(
            "Tenant",
            &Tenant {
                id: "acme".parse().unwrap(),
                display_name: String::new(),
            },
        )
        .with(&[("display_name", text("ACME Corp. — Zürich"))]),
        Ok(())
    );
}

#[test]
fn a_quantity_the_core_refuses_is_at_its_field() {
    use Core::InvalidQuantity;
    let zero = u32v(0);
    // GPUs and their slices.
    gpu().core_refuses(
        "spec.memory_mib",
        u64v(0),
        "spec.memory_mib",
        InvalidQuantity,
        "a GPU must have memory",
    );
    explicit().core_refuses(
        "explicit.gpus[1].spec.memory_mib",
        u64v(0),
        "explicit.gpus[1].spec.memory_mib",
        InvalidQuantity,
        "a GPU must have memory",
    );
    generated().core_refuses(
        "generated.nvl72_su.gpu.memory_mib",
        u64v(0),
        "generated.nvl72_su.gpu.memory_mib",
        InvalidQuantity,
        "a GPU must have memory",
    );
    let w = workload();
    w.core_refuses(
        "constraints.slice.mig.compute_slices",
        zero.clone(),
        "constraints.slice.mig.compute_slices",
        InvalidQuantity,
        "between 1 and 7",
    );
    w.core_refuses(
        "constraints.slice.mig.memory_mib",
        u64v(0),
        "constraints.slice.mig.memory_mib",
        InvalidQuantity,
        "a MIG profile must have memory",
    );
    // Shapes: each degree by its own name.
    for degree in ["tp", "pp", "dp", "ep", "cp"] {
        let path = format!("role_sets[1].shape.{degree}");
        w.core_refuses(
            &path,
            zero.clone(),
            &path,
            InvalidQuantity,
            "a parallelism degree must be at least 1",
        );
    }
    // Role sets.
    w.core_refuses(
        "role_sets[0].replicas",
        zero.clone(),
        "role_sets[0].replicas",
        InvalidQuantity,
        "must be at least 1",
    );
    w.core_refuses(
        "role_sets[1].gpus_per_replica",
        zero.clone(),
        "role_sets[1].gpus_per_replica",
        InvalidQuantity,
        "must be at least 1",
    );
    assert_eq!(
        w.with(&[
            ("role_sets[0].shape", Edit::Clear),
            ("role_sets[0].replicas", u32v(65_536)),
            ("role_sets[0].gpus_per_replica", u32v(65_536)),
        ])
        .unwrap_err()
        .path(),
        "role_sets[0].replicas"
    );
    // No role set at all, and more GPUs than the core counts.
    w.core_refuses(
        "role_sets",
        Edit::Empty,
        "role_sets",
        InvalidQuantity,
        "at least one role set",
    );
    let error = w
        .with(&[
            ("role_sets[0].shape", Edit::Clear),
            ("role_sets[1].shape", Edit::Clear),
            ("role_sets[0].replicas", u32v(u32::MAX)),
            ("role_sets[0].gpus_per_replica", u32v(1)),
        ])
        .unwrap_err();
    assert_eq!(error.path(), "role_sets");
    assert!(error.to_string().contains("overflow"), "{error}");
    // Policies.
    w.core_refuses(
        "spares.spares_per",
        zero.clone(),
        "spares.spares_per",
        InvalidQuantity,
        "two numbers above zero",
    );
    w.core_refuses(
        "spares.per_gpus",
        zero.clone(),
        "spares.per_gpus",
        InvalidQuantity,
        "two numbers above zero",
    );
    w.core_refuses(
        "lifecycle.min_replicas",
        u32v(5),
        "lifecycle.min_replicas",
        InvalidQuantity,
        "must not exceed max_replicas",
    );
    assert_eq!(w.with(&[("lifecycle.min_replicas", u32v(4))]), Ok(()));

    // The fabric.
    nic().core_refuses(
        "bandwidth_mbps",
        u64v(0),
        "bandwidth_mbps",
        InvalidQuantity,
        "a NIC must have bandwidth",
    );
    link().core_refuses(
        "bandwidth_mbps",
        u64v(0),
        "bandwidth_mbps",
        InvalidQuantity,
        "a link must have bandwidth",
    );
    link().core_refuses(
        "oversubscription_bp",
        u32v(9_999),
        "oversubscription_bp",
        InvalidQuantity,
        "at least 10000",
    );
    assert_eq!(
        link().with(&[("oversubscription_bp", u32v(10_000))]),
        Ok(())
    );

    // Queues.
    let q = queue();
    for weight in [0, 10_001, u32::MAX] {
        q.core_refuses(
            "fair_share_weight",
            u32v(weight),
            "fair_share_weight",
            InvalidQuantity,
            "between 1 and 10000",
        );
    }
    assert_eq!(q.with(&[("fair_share_weight", u32v(10_000))]), Ok(()));
    q.core_refuses(
        "allowed_priority_classes",
        Edit::Empty,
        "allowed_priority_classes",
        InvalidQuantity,
        "at least one priority class",
    );

    // Allocations and reservations.
    let a = allocation();
    a.core_refuses(
        "bandwidth[1].mbps",
        u64v(0),
        "bandwidth[1].mbps",
        InvalidQuantity,
        "must reserve something",
    );
    a.core_refuses(
        "partitions[0].gpu_ids",
        Edit::Empty,
        "partitions[0].gpu_ids",
        InvalidQuantity,
        "at least one GPU",
    );
    let r = reservation();
    r.core_refuses(
        "claims[1].gpus",
        zero,
        "claims[1].gpus",
        InvalidQuantity,
        "at least one GPU",
    );
    r.core_refuses(
        "claims",
        Edit::Empty,
        "claims",
        InvalidQuantity,
        "at least one domain",
    );
    let error = r
        .with(&[
            ("claims[0].gpus", u32v(u32::MAX)),
            ("claims[1].gpus", u32v(1)),
        ])
        .unwrap_err();
    assert_eq!(error.path(), "claims");
    assert!(error.to_string().contains("overflow"), "{error}");
}

#[test]
fn what_contradicts_itself_is_at_the_field_or_the_message_that_does() {
    use Core::{ConstraintConflict, DuplicateEntry, Inconsistent, InvalidShape};
    // --- Shapes.
    let w = workload();
    // An expert degree that does not divide the data degree: the shape
    // as a whole.
    w.core_refuses(
        "role_sets[0].shape.ep",
        u32v(3),
        "role_sets[0].shape",
        InvalidShape,
        "does not divide",
    );
    // A world too large to count.
    assert_eq!(
        ParallelismShape::try_from(v1::ParallelismShape {
            tp: 65_536,
            pp: 65_536,
            dp: 1,
            ep: 1,
            cp: 1
        })
        .unwrap_err()
        .path(),
        ""
    );
    // A shape that does not fit its role set under the workload's kind:
    // at the shape of that role set, not the first one.
    w.core_refuses(
        "role_sets[1].replicas",
        u32v(2),
        "role_sets[1].shape",
        InvalidShape,
        "role set ps",
    );
    w.core_refuses(
        "role_sets[0].shape.tp",
        u32v(4),
        "role_sets[0].shape",
        InvalidShape,
        "role set worker",
    );
    // Under inference the shape is of one replica: the same message is
    // refused for the other role set.
    let error = w
        .with(&[("kind", number(v1::WorkloadKind::Inference as i32))])
        .unwrap_err();
    assert_eq!(error.path(), "role_sets[0].shape");
    // And under batch a shape says nothing that could be wrong.
    assert_eq!(
        w.with(&[
            ("kind", number(v1::WorkloadKind::Batch as i32)),
            ("role_sets[1].replicas", u32v(9)),
        ]),
        Ok(())
    );

    // --- Constraints: the constraints as a whole.
    w.core_refuses(
        "constraints.forbid_domains[0].by_id",
        u32v(4),
        "constraints",
        ConstraintConflict,
        "domain/4 is both required and forbidden",
    );
    w.core_refuses(
        "constraints.isolation",
        number(v1::IsolationLevel::ExclusiveNode as i32),
        "constraints",
        ConstraintConflict,
        "a MIG slice shares its GPU",
    );
    // On their own, they are the message itself.
    let constraints =
        sample::<Constraints, v1::Constraints>("Constraints", &samples::full_constraints());
    constraints.core_refuses(
        "isolation",
        number(v1::IsolationLevel::ExclusiveNvlinkDomain as i32),
        "",
        ConstraintConflict,
        "a MIG slice shares its GPU",
    );

    // --- Quotas: at the guarantee that is above its limit.
    let q = queue();
    q.core_refuses(
        "quota[0].guaranteed",
        u32v(129),
        "quota[0].guaranteed",
        ConstraintConflict,
        "above its limit of 128",
    );
    q.core_refuses(
        "quota[1].limit",
        u32v(7),
        "quota[1].guaranteed",
        ConstraintConflict,
        "above its limit of 7",
    );
    assert_eq!(q.with(&[("quota[0].guaranteed", u32v(128))]), Ok(()));

    // --- Domains: all three are about the parent.
    let d = domain();
    d.core_refuses(
        "level",
        number(v1::TopologyLevel::Site as i32),
        "parent_id",
        Inconsistent,
        "a site domain must not have a parent",
    );
    d.core_refuses(
        "parent_id",
        Edit::Clear,
        "parent_id",
        Inconsistent,
        "only a site domain may lack a parent",
    );
    d.core_refuses(
        "parent_id",
        u32v(3),
        "parent_id",
        Inconsistent,
        "cannot be its own parent",
    );
    // --- Links: an end joined to itself is at the second end.
    let same = Edit::Set(Value::Message(reflect::dynamic(
        pool(),
        "Endpoint",
        &v1::Endpoint {
            kind: Some(v1::endpoint::Kind::NicId(2)),
        }
        .encode_to_vec(),
    )));
    link().core_refuses("b", same, "b", Inconsistent, "to itself");

    // --- Allocations: the parts are fine, and do not fit together.
    let a = allocation();
    a.core_refuses("ranks", Edit::Empty, "", Inconsistent, "has no ranks");
    a.core_refuses(
        "ranks[3].rank",
        u32v(9),
        "",
        Inconsistent,
        "rank 3 is missing",
    );
    a.core_refuses(
        "ranks[2].gpu_id",
        u32v(7),
        "",
        DuplicateEntry,
        "duplicate GpuId: 7",
    );
    // A spare that a rank runs on.
    a.core_refuses(
        "spares[0]",
        u32v(17),
        "",
        DuplicateEntry,
        "duplicate GpuId: 17",
    );
    // A partition of a GPU no rank runs on, and one of a GPU that is in
    // another partition already.
    a.core_refuses(
        "partitions[1].gpu_ids[1]",
        u32v(99),
        "",
        Inconsistent,
        "which no rank runs on",
    );
    a.core_refuses(
        "partitions[1].gpu_ids[0]",
        u32v(8),
        "",
        DuplicateEntry,
        "duplicate GpuId: 8",
    );

    // --- Reservations: times out of order.
    let r = reservation();
    r.core_refuses(
        "expires_at_ms",
        u64v(samples::NOW + 600_000),
        "",
        Inconsistent,
        "expected_start",
    );
    r.core_refuses(
        "created_at_ms",
        u64v(samples::NOW + 600_001),
        "",
        Inconsistent,
        "created_at",
    );
    assert_eq!(
        r.with(&[("created_at_ms", u64v(samples::NOW + 600_000))]),
        Ok(())
    );
}

// ---------------------------------------------------------------------
// Every variant, once more, side by side
// ---------------------------------------------------------------------

#[test]
fn every_variant_of_the_error_is_made_by_a_conversion_and_names_its_field() {
    // One message, eight ways to be wrong; each is its own variant, at
    // its own path, with a message a person can act on.
    let w = workload();
    let cases: [(ConvertError, &str, &str); 7] = [
        (
            w.broken("constraints.gpu", Edit::Clear),
            "constraints.gpu",
            "constraints.gpu: missing",
        ),
        (
            w.broken("preferences.bias", number(3)),
            "preferences.bias",
            "preferences.bias: unknown enum value 3",
        ),
        (
            w.broken("kind", number(0)),
            "kind",
            "kind: left unspecified",
        ),
        (
            w.broken("constraints.forbid_domains", Edit::Swap(0, 1)),
            "constraints.forbid_domains[1]",
            "constraints.forbid_domains[1]: not sorted by key",
        ),
        (
            w.broken("role_sets[1].comm.entries", Edit::Repeat(1)),
            "role_sets[1].comm.entries[2]",
            "role_sets[1].comm.entries[2]: duplicate key \"PARALLEL_DIM_DATA\"",
        ),
        (
            w.broken("constraints.slice.mig.compute_slices", u32v(8)),
            "constraints.slice.mig.compute_slices",
            "constraints.slice.mig.compute_slices: 8 is out of range; the most is 7",
        ),
        (
            w.broken("role_sets[0].shape.tp", u32v(0)),
            "role_sets[0].shape.tp",
            "role_sets[0].shape.tp: invalid quantity for tp: 0 (a parallelism degree must be at \
             least 1)",
        ),
    ];
    let invalid = decision().broken("top_reasons", Edit::Empty);
    let mut variants = BTreeSet::new();
    for (error, path, message) in cases.iter().map(|(e, p, m)| (e, *p, *m)).chain([(
        &invalid,
        "top_reasons",
        "top_reasons: the pending record of workload train-llm carries no reason",
    )]) {
        assert_eq!(error.path(), path);
        assert_eq!(error.to_string(), message);
        // As a client receives it: an invalid argument, at the path.
        let detail = v1::ErrorDetail::from(error);
        assert_eq!(detail.code, v1::ErrorCode::InvalidArgument as i32);
        assert_eq!(detail.field_path, path);
        assert_eq!(detail.message, message);
        let status = tonic::Status::from(error);
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            topsched_proto::convert::detail_from_status(&status),
            Some(detail)
        );
        variants.insert(match error {
            ConvertError::Missing { .. } => "Missing",
            ConvertError::UnknownEnum { .. } => "UnknownEnum",
            ConvertError::Unspecified { .. } => "Unspecified",
            ConvertError::Invalid { .. } => "Invalid",
            ConvertError::Unsorted { .. } => "Unsorted",
            ConvertError::Duplicate { .. } => "Duplicate",
            ConvertError::OutOfRange { .. } => "OutOfRange",
            ConvertError::Model { .. } => "Model",
            other => panic!("a variant this test does not know: {other:?}"),
        });
    }
    assert_eq!(
        variants.into_iter().collect::<Vec<_>>(),
        [
            "Duplicate",
            "Invalid",
            "Missing",
            "Model",
            "OutOfRange",
            "UnknownEnum",
            "Unsorted",
            "Unspecified",
        ]
    );
    // The enum has these eight and no other: read from its source.
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/error.rs"),
    )
    .unwrap();
    let body = source
        .split_once("pub enum ConvertError {\n")
        .unwrap()
        .1
        .split_once("\n}\n")
        .unwrap()
        .0;
    let declared = body
        .lines()
        .filter(|line| line.starts_with("    ") && !line.starts_with("     "))
        .filter(|line| line.trim().starts_with(|c: char| c.is_ascii_uppercase()))
        .count();
    assert_eq!(declared, 8);
}

#[test]
fn a_refusal_is_the_same_every_time_and_changes_nothing() {
    // The same broken bytes, converted again and again: the same error.
    let w = workload();
    let bytes = reflect::edited(
        pool(),
        "Workload",
        &w.bytes,
        &[("role_sets[1].shape.dp", u32v(0))],
    );
    let first = (w.convert)(&bytes).unwrap_err();
    for _ in 0..5 {
        assert_eq!((w.convert)(&bytes), Err(first.clone()));
    }
    // The original still converts: breaking a copy broke nothing else.
    assert_eq!((w.convert)(&w.bytes), Ok(()));
    // And a message that was refused, mended, converts.
    let mended = reflect::edited(
        pool(),
        "Workload",
        &bytes,
        &[("role_sets[1].shape.dp", u32v(2))],
    );
    assert_eq!(mended, w.bytes);
    assert_eq!((w.convert)(&mended), Ok(()));
    // The role-set type used on its own reports the path from itself.
    let role = sample::<RoleSet, v1::RoleSet>("RoleSet", &samples::full_workload().role_sets()[1]);
    assert_eq!(role.broken("shape.dp", u32v(0)).path(), "shape.dp");
    let lifecycle = sample::<LifecyclePolicy, v1::LifecyclePolicy>(
        "LifecyclePolicy",
        samples::full_workload().lifecycle(),
    );
    assert_eq!(
        lifecycle.broken("min_replicas", u32v(9)).path(),
        "min_replicas"
    );
}
