//! Round-trip fidelity: what the conversions keep, measured.
//!
//! * Every core value the API carries goes to a message, to bytes, back
//!   to a message and back to the core, and is the value it was; and
//!   again and again, with the same bytes every time. A seeded generator
//!   makes the values, and the test counts what they covered: every
//!   field of every mirrored message, every value of every enum.
//! * Where the schema and the core part ways, a narrower integer, a map
//!   as a list, a tuple as two fields, an enum as a oneof, a default left
//!   out, each mismatch has a test of its own that says exactly what
//!   crosses and how.
//! * A round trip cannot see two fields of one type swapped both ways:
//!   the golden messages at the end are written out by hand.

mod reflect;
mod samples;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, ReflectMessage, Value};
use topsched_admission::queue::CheckState;
use topsched_cycle::{DecisionKind, Notice, Signal};
use topsched_model::allocation::{AllocationState, IsolationClaim, RankAssignment};
use topsched_model::constraints::{
    Constraints, DomainSelector, GpuSelector, IsolationLevel, PlacementBias, Preferences,
    SparePolicy,
};
use topsched_model::gpu::{GpuModel, GpuSlice, GpuSpec, MigProfile};
use topsched_model::health::{ComponentRef, HealthRecord, HealthState, Placeability, RiskScore};
use topsched_model::ids::{
    DomainId, DurationMs, GpuId, LinkId, NicId, NodeId, PlaneId, RailId, SwitchId, Timestamp,
};
use topsched_model::reasons::{Reason, ReasonCode};
use topsched_model::reservation::ReservationState;
use topsched_model::shape::{CommProfile, ParallelDim};
use topsched_model::tenancy::{Queue, Quota};
use topsched_model::topology::{Domain, Gpu, Nic, Switch, TopologyLevel};
use topsched_model::workload::{LifecyclePolicy, RoleSet, Workload, WorkloadKind};
use topsched_placement::{ScoreBreakdown, ScoreTerm};
use topsched_proto::convert::{
    domain_view, enum_from_i32, topology_summary, workload_from_submission,
};
use topsched_proto::{v1, ConvertError};
use topsched_topology::generators::{
    self, DualPlaneParams, FabricParams, FatTreeParams, GeneratorSpec, HgxSuperpodParams,
    Nvl72SuParams,
};
use topsched_topology::spec::{GpuSpecEntry, LinkSpec, SwitchSpec, TopologySpec};

use samples::{at, Rng, Visit, NOW};

/// How often a value is encoded, and how often it goes round, before it
/// is believed.
const REPEATS: usize = 4;

// ---------------------------------------------------------------------
// One value, all the way round
// ---------------------------------------------------------------------

/// `value` to a message, to bytes, back to a message and back to the
/// core; and round again. Returns the bytes, which are the same every
/// time.
#[track_caller]
fn round_trip<C, P>(value: &C) -> Vec<u8>
where
    C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug,
    P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone,
{
    let message = P::from(value);
    let bytes = message.encode_to_vec();
    // Repeated encodings: of the same message, and of the message made
    // afresh from the same value.
    for _ in 0..REPEATS {
        assert_eq!(message.clone().encode_to_vec(), bytes, "{value:?}");
        assert_eq!(P::from(value).encode_to_vec(), bytes, "{value:?}");
    }
    let decoded = P::decode(bytes.as_slice()).expect("what was encoded decodes");
    assert_eq!(decoded, message, "the bytes lost something of {value:?}");
    let mut back = C::try_from(decoded)
        .unwrap_or_else(|error| panic!("{value:?} does not come back: {error}"));
    assert_eq!(&back, value);
    // The message is a fixed point too.
    let again = C::try_from(message.clone()).expect("converted a moment ago");
    assert_eq!(P::from(&again), message);
    // Round and round: nothing drifts.
    for round in 0..REPEATS {
        let next = P::from(&back);
        assert_eq!(next.encode_to_vec(), bytes, "round {round} of {value:?}");
        back = C::try_from(P::decode(bytes.as_slice()).unwrap()).unwrap();
        assert_eq!(&back, value, "round {round}");
    }
    bytes
}

// ---------------------------------------------------------------------
// The corpus, and what it covered
// ---------------------------------------------------------------------

#[derive(Default)]
struct TypeStats {
    values: usize,
    bytes: usize,
    encodings: BTreeSet<Vec<u8>>,
}

struct Tally {
    pool: DescriptorPool,
    types: BTreeMap<&'static str, TypeStats>,
    /// `(message, field)` of every field some value set.
    fields: BTreeSet<(String, String)>,
    /// `(enum, number)` of every enum value some field held.
    enum_values: BTreeSet<(String, i32)>,
}

impl Tally {
    fn new() -> Self {
        Self {
            pool: reflect::pool(),
            types: BTreeMap::new(),
            fields: BTreeSet::new(),
            enum_values: BTreeSet::new(),
        }
    }

    /// Notes what the message of `ty` in `bytes` sets, and holds another
    /// encoder to the same bytes: prost-reflect, which knows the message
    /// from the descriptor alone.
    fn note(&mut self, ty: &'static str, bytes: &[u8]) {
        let message = reflect::dynamic(&self.pool, ty, bytes);
        assert_eq!(
            message.encode_to_vec(),
            bytes,
            "{ty}: the descriptor's encoding is not the generated code's"
        );
        self.cover(&message);
        let stats = self.types.entry(ty).or_default();
        stats.values += 1;
        stats.bytes += bytes.len();
        stats.encodings.insert(bytes.to_vec());
    }

    fn cover(&mut self, message: &DynamicMessage) {
        let name = reflect::short(message.descriptor().full_name()).to_owned();
        for (field, value) in message.fields() {
            self.fields.insert((name.clone(), field.name().to_owned()));
            let items: Vec<&Value> = match value {
                Value::List(items) => items.iter().collect(),
                one => vec![one],
            };
            for item in items {
                match item {
                    Value::Message(inner) => self.cover(inner),
                    Value::EnumNumber(number) => {
                        let enumeration = reflect::enum_of(&field).expect("an enum field");
                        self.enum_values
                            .insert((reflect::short(enumeration.full_name()).to_owned(), *number));
                    }
                    _ => {}
                }
            }
        }
    }
}

impl Visit for Tally {
    fn visit<C, P>(&mut self, ty: &'static str, value: C)
    where
        C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug + Clone + 'static,
        P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone + 'static,
    {
        let bytes = round_trip::<C, P>(&value);
        self.note(ty, &bytes);
    }
}

/// The messages and enums of the files the conversions cover that no
/// core type converts to, and why.
const NOT_CONVERTED: &[(&str, &str)] = &[
    (
        "WorkloadStatus",
        "the engine's view of a workload; built in topsched-api",
    ),
    (
        "WorkloadView",
        "the engine's view of a workload; built in topsched-api",
    ),
    (
        "WorkloadPhase",
        "the engine's view of a workload; built in topsched-api",
    ),
    (
        "Placeability",
        "converts as an enum, and no message carries it",
    ),
];

const COVERED_FILES: [&str; 3] = [
    "topsched/v1/state.proto",
    "topsched/v1/topology.proto",
    "topsched/v1/workload.proto",
];

/// The shared messages the conversions cover; the rest of common.proto is
/// paging and errors.
const COVERED_COMMON: [&str; 3] = ["Reason", "ReasonTrail", "Label"];

#[test]
fn every_core_value_comes_back_as_it_was_and_encodes_the_same_every_time() {
    const SEEDS: [u64; 3] = [1, 0x5eed, 20_480];
    const ROUNDS: usize = 150;
    let mut tally = Tally::new();
    for seed in SEEDS {
        samples::corpus(&mut Rng::new(seed), ROUNDS, &mut tally);
    }
    // What is built and not converted back: a summary, and an event.
    for spec in [
        GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
        GeneratorSpec::Nvl72Su(Nvl72SuParams::default()),
        GeneratorSpec::DualPlane(DualPlaneParams::default()),
        GeneratorSpec::FatTree(FatTreeParams::default()),
    ] {
        let topology = generators::generate(&spec).unwrap();
        tally.note(
            "TopologySummary",
            &topology_summary(&topology).encode_to_vec(),
        );
    }
    let mut rng = Rng::new(7);
    for index in 1..=20 {
        let notice = samples::notice(&mut rng);
        let event = v1::NoticeEvent::from((rng.u64().max(1), index, index, &notice));
        tally.note("NoticeEvent", &event.encode_to_vec());
    }

    // --- Measured: every type, every value.
    let per_type = SEEDS.len() * ROUNDS;
    assert_eq!(tally.types.len(), samples::CORPUS_TYPES + 2);
    let mut total_values = 0;
    let mut total_bytes = 0;
    for (ty, stats) in &tally.types {
        if !["TopologySummary", "NoticeEvent"].contains(ty) {
            assert_eq!(stats.values, per_type, "{ty}");
        }
        // The generator is not stuck on one value of anything.
        assert!(
            stats.encodings.len() >= 3,
            "{ty}: {} distinct values only",
            stats.encodings.len()
        );
        total_values += stats.values;
        total_bytes += stats.bytes;
    }
    // The types with much to say said much of it.
    for ty in [
        "Workload",
        "Allocation",
        "DecisionRecord",
        "Queue",
        "Domain",
    ] {
        assert!(
            tally.types[ty].encodings.len() > per_type * 9 / 10,
            "{ty}: {} distinct of {per_type}",
            tally.types[ty].encodings.len()
        );
    }

    // --- Measured: every field of every message the conversions cover
    // was set by some value, and every enum value was held by some field.
    let excluded: BTreeSet<&str> = NOT_CONVERTED.iter().map(|(name, _)| *name).collect();
    let mut fields = BTreeSet::new();
    let mut enum_values = BTreeSet::new();
    for message in tally.pool.all_messages() {
        let name = reflect::short(message.full_name());
        let file = message.parent_file();
        let covered = COVERED_FILES.contains(&file.name())
            || (file.name() == "topsched/v1/common.proto" && COVERED_COMMON.contains(&name));
        if !covered || excluded.contains(name) {
            continue;
        }
        for field in message.fields() {
            fields.insert((name.to_owned(), field.name().to_owned()));
        }
    }
    for enumeration in tally.pool.all_enums() {
        let name = reflect::short(enumeration.full_name());
        let file = enumeration.parent_file();
        let covered =
            COVERED_FILES.contains(&file.name()) || ["ReasonCode", "TopologyLevel"].contains(&name);
        if !covered || excluded.contains(name) {
            continue;
        }
        for value in enumeration.values().filter(|value| value.number() != 0) {
            enum_values.insert((name.to_owned(), value.number()));
        }
    }
    let unset: Vec<_> = fields.difference(&tally.fields).collect();
    assert!(unset.is_empty(), "no value set these fields: {unset:#?}");
    let unseen: Vec<_> = enum_values.difference(&tally.enum_values).collect();
    assert!(unseen.is_empty(), "no field held these values: {unseen:#?}");
    // And nothing was unspecified on the way out.
    let unspecified: Vec<_> = tally
        .enum_values
        .iter()
        .filter(|(_, number)| *number == 0)
        .collect();
    assert!(unspecified.is_empty(), "{unspecified:?}");
    // The exclusions are real, and are all there is.
    for (name, why) in NOT_CONVERTED {
        let exists = tally
            .pool
            .get_message_by_name(&format!("topsched.v1.{name}"))
            .is_some()
            || tally
                .pool
                .get_enum_by_name(&format!("topsched.v1.{name}"))
                .is_some();
        assert!(exists && !why.is_empty(), "{name}");
        assert!(
            !tally.fields.iter().any(|(message, _)| message == name),
            "{name} is converted after all"
        );
    }

    println!(
        "round trips: {total_values} values of {} types, {total_bytes} bytes, each encoded {} \
         times and taken round {} times: all came back as they were, with the same bytes; \
         {}/{} fields and {}/{} enum values of the covered messages were set",
        tally.types.len(),
        2 * REPEATS + 1,
        REPEATS + 1,
        fields.len(),
        fields.len(),
        enum_values.len(),
        enum_values.len(),
    );
}

#[test]
fn the_same_seed_makes_the_same_bytes() {
    // The corpus is a measure only if it is the same corpus every run.
    struct Bytes(Vec<u8>);
    impl Visit for Bytes {
        fn visit<C, P>(&mut self, _: &'static str, value: C)
        where
            C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug + Clone + 'static,
            P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone + 'static,
        {
            self.0
                .extend(P::from(&value).encode_length_delimited_to_vec());
        }
    }
    let run = |seed| {
        let mut bytes = Bytes(Vec::new());
        samples::corpus(&mut Rng::new(seed), 20, &mut bytes);
        bytes.0
    };
    assert_eq!(run(42), run(42));
    assert_ne!(run(42), run(43));
}

// ---------------------------------------------------------------------
// Mismatch: enums are numbers, one more than the core's index
// ---------------------------------------------------------------------

/// Every variant of a core enum, in its declaration order, against the
/// generated enum `P`.
#[track_caller]
fn check_enum<C, P>(name: &str, all: &[C]) -> usize
where
    C: TryFrom<P, Error = ConvertError> + Copy + PartialEq + fmt::Debug,
    P: From<C>
        + for<'a> From<&'a C>
        + Into<i32>
        + TryFrom<i32>
        + Default
        + Copy
        + PartialEq
        + fmt::Debug,
{
    for (index, core) in all.iter().enumerate() {
        let wire = P::from(*core);
        let number: i32 = wire.into();
        // The schema numbers from one, in the core's order.
        assert_eq!(number, index as i32 + 1, "{name}: {core:?}");
        assert_eq!(P::from(core), wire, "{name}: by reference");
        assert_eq!(C::try_from(wire), Ok(*core), "{name}");
        assert_eq!(enum_from_i32::<P>(number, "field"), Ok(wire), "{name}");
        // Again and again.
        for _ in 0..REPEATS {
            assert_eq!(P::from(C::try_from(wire).unwrap()), wire);
        }
    }
    // Zero is no value of the core's, and the number past the last is no
    // value of the schema's: the list above is all of them.
    assert_eq!(
        C::try_from(P::default()),
        Err(ConvertError::Unspecified {
            path: String::new()
        }),
        "{name}"
    );
    assert_eq!(
        enum_from_i32::<P>(0, "field"),
        Err(ConvertError::Unspecified {
            path: "field".into()
        }),
        "{name}"
    );
    let past = all.len() as i32 + 1;
    assert_eq!(
        enum_from_i32::<P>(past, "field"),
        Err(ConvertError::UnknownEnum {
            path: "field".into(),
            value: past
        }),
        "{name}: the schema has a value the core's list lacks"
    );
    all.len()
}

#[test]
fn every_enum_converts_both_ways_numbered_from_one_in_the_cores_order() {
    let placeability = [
        Placeability::Placeable,
        Placeability::Avoid,
        Placeability::Excluded,
    ];
    let checked = [
        check_enum::<_, v1::ReasonCode>("ReasonCode", &ReasonCode::ALL),
        check_enum::<_, v1::TopologyLevel>("TopologyLevel", &TopologyLevel::ALL),
        check_enum::<_, v1::SwitchRole>("SwitchRole", &samples::SWITCH_ROLES),
        check_enum::<_, v1::LinkKind>("LinkKind", &samples::LINK_KINDS),
        check_enum::<_, v1::HealthState>("HealthState", &HealthState::ALL),
        check_enum::<_, v1::Placeability>("Placeability", &placeability),
        check_enum::<_, v1::ParallelDim>("ParallelDim", &ParallelDim::ALL),
        check_enum::<_, v1::Collective>("Collective", &samples::COLLECTIVES),
        check_enum::<_, v1::IsolationLevel>("IsolationLevel", &samples::ISOLATION_LEVELS),
        check_enum::<_, v1::PlacementBias>("PlacementBias", &samples::PLACEMENT_BIASES),
        check_enum::<_, v1::WorkloadKind>("WorkloadKind", &WorkloadKind::ALL),
        check_enum::<_, v1::AllocationState>("AllocationState", &AllocationState::ALL),
        check_enum::<_, v1::ReservationState>("ReservationState", &ReservationState::ALL),
        check_enum::<_, v1::ScoreTerm>("ScoreTerm", &ScoreTerm::ALL),
        check_enum::<_, v1::DecisionKind>("DecisionKind", &DecisionKind::ALL),
    ];
    // Every enum of the schema is one of these, or one of the three that
    // mirror no unit enum of the core.
    let pool = reflect::pool();
    let others = ["KnownGpuModel", "WorkloadPhase", "ErrorCode"];
    assert_eq!(pool.all_enums().count(), checked.len() + others.len());
    println!(
        "enums: {} enums, {} values, both ways",
        checked.len(),
        checked.iter().sum::<usize>()
    );
}

/// The variants of the enum `name` in a file of the core, as declared.
fn core_variants(file: &str, name: &str) -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let body = text
        .split_once(&format!("pub enum {name} {{\n"))
        .unwrap_or_else(|| panic!("{file} declares no {name}"))
        .1
        .split_once("\n}\n")
        .unwrap()
        .0;
    body.lines()
        .filter(|line| line.starts_with("    ") && !line.starts_with("     "))
        .map(str::trim)
        .filter(|line| line.starts_with(|c: char| c.is_ascii_uppercase()))
        .map(|line| {
            line.chars()
                .take_while(char::is_ascii_alphanumeric)
                .collect()
        })
        .collect()
}

#[test]
fn the_conversions_know_every_variant_of_the_cores_open_enums() {
    // `Signal` and `GpuModel` are `#[non_exhaustive]`: the conversions
    // match them with a wildcard that sends nothing. Nothing may reach
    // it: every variant the core declares converts to a member that is
    // set, and comes back.
    let signals = core_variants("../../core/topsched-cycle/src/inputs.rs", "Signal");
    assert_eq!(signals.len() as u64, samples::SIGNAL_KINDS);
    let mut rng = Rng::new(3);
    let pool = reflect::pool();
    for (index, variant) in signals.iter().enumerate() {
        let signal = samples::signal_of(&mut rng, index as u64);
        assert!(
            format!("{signal:?}").starts_with(variant.as_str()),
            "{variant} is not variant {index}"
        );
        let wire = v1::Signal::from(&signal);
        assert!(wire.kind.is_some(), "{variant} travels as nothing");
        // As the member of its own number.
        let dynamic = reflect::dynamic(&pool, "Signal", &wire.encode_to_vec());
        let numbers: Vec<u32> = dynamic.fields().map(|(field, _)| field.number()).collect();
        assert_eq!(numbers, [index as u32 + 1], "{variant}");
        assert_eq!(Signal::try_from(wire), Ok(signal));
    }

    let models = core_variants("../../core/topsched-model/src/gpu.rs", "GpuModel");
    assert_eq!(models.len(), samples::KNOWN_MODELS.len() + 1);
    assert_eq!(models.last().map(String::as_str), Some("Other"));
    for (index, model) in samples::KNOWN_MODELS.iter().enumerate() {
        assert_eq!(format!("{model:?}"), models[index]);
        assert_eq!(
            v1::GpuModel::from(model),
            v1::GpuModel {
                kind: Some(v1::gpu_model::Kind::Known(index as i32 + 1))
            }
        );
        round_trip::<GpuModel, v1::GpuModel>(model);
    }
    // And `KnownGpuModel` has no value past them.
    assert!(v1::KnownGpuModel::try_from(samples::KNOWN_MODELS.len() as i32 + 1).is_err());
    // The same for the reason codes, which the core lists itself.
    let codes = core_variants("../../core/topsched-model/src/reasons.rs", "ReasonCode");
    assert_eq!(codes.len(), ReasonCode::ALL.len());
    for code in ReasonCode::ALL {
        assert_ne!(v1::ReasonCode::from(code), v1::ReasonCode::Unspecified);
    }
}

// ---------------------------------------------------------------------
// Mismatch: the core's integers are narrower than the wire's
// ---------------------------------------------------------------------

#[test]
fn the_widest_value_of_every_narrow_integer_crosses_whole() {
    let spec = samples::h100();
    // u8 NUMA nodes and u16 rails in uint32 fields.
    for numa_node in [0, 1, 127, u8::MAX] {
        let gpu = Gpu {
            numa_node,
            ..samples::full_gpu()
        };
        assert_eq!(v1::Gpu::from(&gpu).numa_node, u32::from(numa_node));
        round_trip::<Gpu, v1::Gpu>(&gpu);
        for rail in [0, 1, u16::MAX] {
            let nic = Nic::new(
                NicId::new(u32::MAX),
                NodeId::new(0),
                RailId::new(rail),
                PlaneId::new(u32::MAX),
                DomainId::new(0),
                numa_node,
                u64::MAX,
            )
            .unwrap();
            let wire = v1::Nic::from(&nic);
            assert_eq!(
                (wire.rail_id, wire.numa_node),
                (rail.into(), numa_node.into())
            );
            round_trip::<Nic, v1::Nic>(&nic);
        }
        let entry = GpuSpecEntry {
            name: None,
            node: "n".into(),
            spec: spec.clone(),
            nvlink_domain: "d".into(),
            pcie_switch: "p".into(),
            numa_node,
        };
        round_trip::<GpuSpecEntry, v1::GpuSpecEntry>(&entry);
    }
    // A u16 partition key.
    for pkey in [0, 1, 0x7fff, 0x8001, u16::MAX] {
        let claim = IsolationClaim::IbPartition { pkey };
        assert_eq!(
            v1::IsolationClaim::from(claim),
            v1::IsolationClaim {
                kind: Some(v1::isolation_claim::Kind::IbPkey(u32::from(pkey)))
            }
        );
        round_trip::<IsolationClaim, v1::IsolationClaim>(&claim);
    }
    // A u32 network identifier, which fits as it is.
    round_trip::<IsolationClaim, v1::IsolationClaim>(&IsolationClaim::TenantNetwork {
        vni: u32::MAX,
    });
    // One to seven compute slices in a u8.
    for slices in 1..=7 {
        let profile = MigProfile::new("7g.80gb", slices, u64::MAX).unwrap();
        assert_eq!(
            v1::MigProfile::from(&profile).compute_slices,
            u32::from(slices)
        );
        round_trip::<MigProfile, v1::MigProfile>(&profile);
    }
    // A risk of at most a thousand in a u16.
    for risk in [0, 1, 999, 1_000] {
        let record = HealthRecord::new(
            ComponentRef::Plane(PlaneId::new(0)),
            HealthState::BurnIn,
            RiskScore::new(risk).unwrap(),
            Vec::new(),
            at(u64::MAX),
        );
        assert_eq!(v1::HealthRecord::from(&record).risk, u32::from(risk));
        round_trip::<HealthRecord, v1::HealthRecord>(&record);
    }
    // Times and durations are 64 bits both sides: the last millisecond
    // crosses.
    let lifecycle = LifecyclePolicy::new(
        false,
        DurationMs::from_millis(u64::MAX),
        Some(u32::MAX),
        Some(u32::MAX),
        Some(DurationMs::from_millis(u64::MAX)),
    )
    .unwrap();
    round_trip::<LifecyclePolicy, v1::LifecyclePolicy>(&lifecycle);
    // A signed priority, at both ends.
    for value in [i32::MIN, -1, 0, i32::MAX] {
        let class = topsched_model::tenancy::PriorityClass {
            name: "p".parse().unwrap(),
            value,
            preemptible: false,
            can_preempt: false,
        };
        assert_eq!(v1::PriorityClass::from(&class).value, value);
        round_trip::<_, v1::PriorityClass>(&class);
    }
}

// ---------------------------------------------------------------------
// Mismatch: an Option is presence, and zero is a value
// ---------------------------------------------------------------------

/// Two core values that differ only in an `Option` are different on the
/// wire, and each comes back as itself.
#[track_caller]
fn told_apart<C, P>(none: &C, zero: &C)
where
    C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug,
    P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone,
{
    assert_ne!(none, zero);
    let (a, b) = (round_trip::<C, P>(none), round_trip::<C, P>(zero));
    assert_ne!(a, b, "{none:?} and {zero:?} are the same bytes");
    // What is absent takes no bytes; what is present and zero takes some.
    assert!(a.len() < b.len(), "{none:?} is not shorter than {zero:?}");
}

#[test]
fn an_absent_option_and_a_present_zero_are_told_apart() {
    // IDs: domain 0, plane 0 and NIC 0 are a domain, a plane and a NIC.
    told_apart::<Reason, v1::Reason>(
        &Reason::new(ReasonCode::QuotaExceeded),
        &Reason::new(ReasonCode::QuotaExceeded).in_domain(DomainId::new(0)),
    );
    let switch = |plane| Switch {
        id: SwitchId::new(0),
        role: topsched_model::topology::SwitchRole::Leaf,
        plane,
        domain: DomainId::new(0),
    };
    told_apart::<Switch, v1::Switch>(&switch(None), &switch(Some(PlaneId::new(0))));
    let rank = |nic| RankAssignment {
        rank: 0,
        role: String::new(),
        gpu: GpuId::new(0),
        nic,
    };
    told_apart::<RankAssignment, v1::RankAssignment>(&rank(None), &rank(Some(NicId::new(0))));
    let switch_spec = |plane| SwitchSpec {
        name: "s".into(),
        role: topsched_model::topology::SwitchRole::Spine,
        plane,
        domain: "d".into(),
    };
    told_apart::<SwitchSpec, v1::SwitchSpec>(&switch_spec(None), &switch_spec(Some(0)));

    // Numbers and texts: zero replicas, no crossings, an empty note.
    let lifecycle = |min, runtime: Option<u64>| {
        LifecyclePolicy::new(
            false,
            DurationMs::ZERO,
            min,
            None,
            runtime.map(DurationMs::from_millis),
        )
        .unwrap()
    };
    told_apart::<LifecyclePolicy, v1::LifecyclePolicy>(
        &lifecycle(None, None),
        &lifecycle(Some(0), None),
    );
    told_apart::<LifecyclePolicy, v1::LifecyclePolicy>(
        &lifecycle(None, None),
        &lifecycle(None, Some(0)),
    );
    let preferences = |max| Preferences {
        bias: PlacementBias::Pack,
        preferred_domains: Vec::new(),
        max_oversubscribed_crossings: max,
    };
    told_apart::<Preferences, v1::Preferences>(&preferences(None), &preferences(Some(0)));
    let constraints = |plane, firmware: Option<&str>| {
        Constraints::new(
            GpuSelector::MinMemory { mib: 0 },
            GpuSlice::Whole,
            Vec::new(),
            Vec::new(),
            plane,
            IsolationLevel::Shared,
            None,
            firmware.map(str::to_owned),
        )
    };
    told_apart::<Constraints, v1::Constraints>(
        &constraints(None, None),
        &constraints(Some(PlaneId::new(0)), None),
    );
    told_apart::<Constraints, v1::Constraints>(
        &constraints(None, None),
        &constraints(None, Some("")),
    );
    let mut record = samples::full_decision_record();
    record.kind = DecisionKind::Placed;
    record.top_reasons.clear();
    record.workload = None;
    record.score = None;
    record.admission = None;
    record.scope = None;
    let mut with = record.clone();
    with.scope = Some(DomainId::new(0));
    told_apart::<_, v1::DecisionRecord>(&record, &with);
    let mut with = record.clone();
    with.admission = Some(String::new());
    told_apart::<_, v1::DecisionRecord>(&record, &with);
    let mut with = record.clone();
    with.score = Some(ScoreBreakdown::new());
    told_apart::<_, v1::DecisionRecord>(&record, &with);

    // A profile that is there and empty is not no profile.
    let role = |comm| RoleSet::new("r", 1, 1, None, comm).unwrap();
    told_apart::<RoleSet, v1::RoleSet>(&role(None), &role(Some(CommProfile::default())));
    // A name that is there and empty is not no name.
    let entry = |name: Option<&str>| GpuSpecEntry {
        name: name.map(str::to_owned),
        node: "n".into(),
        spec: samples::h100(),
        nvlink_domain: "d".into(),
        pcie_switch: "p".into(),
        numa_node: 0,
    };
    told_apart::<GpuSpecEntry, v1::GpuSpecEntry>(&entry(None), &entry(Some("")));
}

// ---------------------------------------------------------------------
// Mismatch: the core's maps and sets are sorted lists on the wire
// ---------------------------------------------------------------------

#[test]
fn a_map_is_a_sorted_list_however_it_was_built() {
    // Labels: the order of insertion is not the order on the wire.
    let pairs = [("zone", "a"), ("rack", "r12"), ("Team", "infra"), ("", "x")];
    let forward: BTreeMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let backward: BTreeMap<String, String> = pairs
        .iter()
        .rev()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let domain = |labels| {
        Domain::new(
            DomainId::new(1),
            TopologyLevel::Leaf,
            Some(DomainId::new(0)),
            "leaf",
            labels,
        )
        .unwrap()
    };
    let wire = v1::Domain::from(&domain(forward));
    assert_eq!(wire, v1::Domain::from(&domain(backward)));
    let keys: Vec<&str> = wire.labels.iter().map(|label| label.key.as_str()).collect();
    // As bytes sort: the empty key, then upper case, then lower.
    assert_eq!(keys, ["", "Team", "rack", "zone"]);
    round_trip::<Domain, v1::Domain>(&Domain::try_from(wire).unwrap());

    // A set of models: known ones in the core's order, then others by
    // name.
    let models = [
        GpuModel::other("zeta").unwrap(),
        GpuModel::B300,
        GpuModel::other("alpha").unwrap(),
        GpuModel::H100Sxm,
        GpuModel::Gb200,
    ];
    let selector = GpuSelector::AnyOf(models.iter().cloned().collect());
    let reversed = GpuSelector::AnyOf(models.iter().rev().cloned().collect());
    let wire = v1::GpuSelector::from(&selector);
    assert_eq!(wire, v1::GpuSelector::from(&reversed));
    use v1::gpu_model::Kind;
    let Some(v1::gpu_selector::Kind::AnyOf(set)) = &wire.kind else {
        panic!("{wire:?}");
    };
    assert_eq!(
        set.models
            .iter()
            .map(|m| m.kind.clone().unwrap())
            .collect::<Vec<_>>(),
        [
            Kind::Known(v1::KnownGpuModel::H100Sxm as i32),
            Kind::Known(v1::KnownGpuModel::Gb200 as i32),
            Kind::Known(v1::KnownGpuModel::B300 as i32),
            Kind::Other("alpha".into()),
            Kind::Other("zeta".into()),
        ]
    );
    round_trip::<GpuSelector, v1::GpuSelector>(&selector);
    // An empty set is a set: it matches nothing, and is not no selector.
    let nothing = GpuSelector::AnyOf(BTreeSet::new());
    assert_eq!(
        v1::GpuSelector::from(&nothing),
        v1::GpuSelector {
            kind: Some(v1::gpu_selector::Kind::AnyOf(v1::GpuModelSet::default()))
        }
    );
    round_trip::<GpuSelector, v1::GpuSelector>(&nothing);

    // Score terms and communication entries: by the core's order of the
    // key, which is the order of the schema's numbers.
    let mut score = ScoreBreakdown::new();
    for term in ScoreTerm::ALL.into_iter().rev() {
        score.add(term, 7, 1);
    }
    let wire = v1::ScoreBreakdown::from(&score);
    assert_eq!(
        wire.terms
            .iter()
            .map(|entry| entry.term)
            .collect::<Vec<_>>(),
        (1..=7).collect::<Vec<_>>()
    );
    round_trip::<ScoreBreakdown, v1::ScoreBreakdown>(&score);
    let comm = samples::full_comm();
    assert_eq!(
        v1::CommProfile::from(&comm)
            .entries
            .iter()
            .map(|entry| entry.dim)
            .collect::<Vec<_>>(),
        [v1::ParallelDim::Tensor as i32, v1::ParallelDim::Data as i32]
    );
}

#[test]
fn what_the_core_sorts_on_its_way_in_leaves_sorted() {
    // These constructors sort what they are given; the message of the
    // value is in the schema's order whatever order that was, so it
    // converts back.
    let record = HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(1)),
        HealthState::Degraded,
        RiskScore::new(10).unwrap(),
        vec!["xid 79".into(), "ecc".into(), "xid 79".into()],
        at(NOW),
    );
    assert_eq!(v1::HealthRecord::from(&record).reasons, ["ecc", "xid 79"]);
    round_trip::<HealthRecord, v1::HealthRecord>(&record);

    let constraints = Constraints::new(
        GpuSelector::Model(GpuModel::B200),
        GpuSlice::Whole,
        vec![
            samples::label_selector(),
            DomainSelector::ById(DomainId::new(9)),
            DomainSelector::ById(DomainId::new(2)),
            DomainSelector::ById(DomainId::new(9)),
        ],
        Vec::new(),
        None,
        IsolationLevel::ExclusiveNode,
        None,
        None,
    );
    let wire = v1::Constraints::from(&constraints);
    use v1::domain_selector::Kind;
    assert_eq!(
        wire.require_domains
            .iter()
            .map(|selector| selector.kind.clone().unwrap())
            .collect::<Vec<_>>(),
        [
            Kind::ById(2),
            Kind::ById(9),
            Kind::ByLabel(v1::LabelSelector {
                level: v1::TopologyLevel::Leaf as i32,
                key: "rack".into(),
                value: "r12".into()
            })
        ]
    );
    round_trip::<Constraints, v1::Constraints>(&constraints);

    // An allocation given its parts in any order.
    let ordered = samples::full_allocation();
    let wire = v1::Allocation::from(&ordered);
    assert_eq!(
        wire.ranks.iter().map(|r| r.rank).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(wire.spares, [20, 21]);
    assert_eq!(
        wire.bandwidth.iter().map(|b| b.link_id).collect::<Vec<_>>(),
        [4, 9]
    );
    assert_eq!(
        wire.partitions
            .iter()
            .map(|p| p.nvlink_domain_id)
            .collect::<Vec<_>>(),
        [4, 5]
    );
    // Preferred domains are not sorted: the most preferred comes first,
    // and stays first.
    let preferences = Preferences {
        bias: PlacementBias::Pack,
        preferred_domains: vec![
            DomainSelector::ById(DomainId::new(9)),
            DomainSelector::ById(DomainId::new(2)),
            DomainSelector::ById(DomainId::new(9)),
        ],
        max_oversubscribed_crossings: None,
    };
    assert_eq!(
        v1::Preferences::from(&preferences)
            .preferred_domains
            .iter()
            .map(|selector| selector.kind.clone().unwrap())
            .collect::<Vec<_>>(),
        [Kind::ById(9), Kind::ById(2), Kind::ById(9)]
    );
    round_trip::<Preferences, v1::Preferences>(&preferences);
}

// ---------------------------------------------------------------------
// Mismatch: the shapes of enums that carry data
// ---------------------------------------------------------------------

#[test]
fn every_shape_of_variant_has_its_shape_of_message() {
    // A tuple in an Option is two optional fields.
    let none = SparePolicy::NONE;
    assert_eq!(v1::SparePolicy::from(&none), v1::SparePolicy::default());
    assert!(round_trip::<SparePolicy, v1::SparePolicy>(&none).is_empty());
    let one_in_64 = SparePolicy::new(Some((1, 64))).unwrap();
    assert_eq!(
        v1::SparePolicy::from(&one_in_64),
        v1::SparePolicy {
            spares_per: Some(1),
            per_gpus: Some(64)
        }
    );
    round_trip::<SparePolicy, v1::SparePolicy>(&one_in_64);
    round_trip::<SparePolicy, v1::SparePolicy>(
        &SparePolicy::new(Some((u32::MAX, u32::MAX))).unwrap(),
    );

    // A variant with one named field is a scalar member.
    assert_eq!(
        v1::GpuSelector::from(&GpuSelector::MinMemory { mib: 81_920 }),
        v1::GpuSelector {
            kind: Some(v1::gpu_selector::Kind::MinMemoryMib(81_920))
        }
    );
    assert_eq!(
        v1::IsolationClaim::from(IsolationClaim::TenantNetwork { vni: 5_001 }),
        v1::IsolationClaim {
            kind: Some(v1::isolation_claim::Kind::TenantVni(5_001))
        }
    );
    // Zero is a value of a member: the member is still the one set.
    for selector in [
        GpuSelector::MinMemory { mib: 0 },
        GpuSelector::AnyOf(BTreeSet::new()),
    ] {
        assert!(!round_trip::<GpuSelector, v1::GpuSelector>(&selector).is_empty());
    }
    for claim in [
        IsolationClaim::IbPartition { pkey: 0 },
        IsolationClaim::TenantNetwork { vni: 0 },
    ] {
        assert!(!round_trip::<IsolationClaim, v1::IsolationClaim>(&claim).is_empty());
    }
    assert_ne!(
        v1::IsolationClaim::from(IsolationClaim::IbPartition { pkey: 0 }),
        v1::IsolationClaim::from(IsolationClaim::TenantNetwork { vni: 0 })
    );

    // A variant that carries nothing is an empty message, which is on
    // the wire all the same.
    assert_eq!(
        v1::GpuSlice::from(&GpuSlice::Whole),
        v1::GpuSlice {
            kind: Some(v1::gpu_slice::Kind::Whole(v1::gpu_slice::Whole {}))
        }
    );
    assert_eq!(
        round_trip::<GpuSlice, v1::GpuSlice>(&GpuSlice::Whole),
        [0x0a, 0x00]
    );
    // A unit enum that the schema carries as a oneof.
    let wires: Vec<Vec<u8>> = samples::CHECK_STATES
        .iter()
        .map(round_trip::<CheckState, v1::CheckState>)
        .collect();
    assert_eq!(wires, [[0x0a, 0x00], [0x12, 0x00], [0x1a, 0x00]]);
    for state in samples::CHECK_STATES {
        assert_eq!(v1::CheckState::from(state), v1::CheckState::from(&state));
    }

    // A variant that holds one unnamed value is a message of one field.
    let created = Notice::ReservationCreated("resv-3".parse().unwrap());
    assert_eq!(
        v1::Notice::from(&created),
        v1::Notice {
            kind: Some(v1::notice::Kind::ReservationCreated(
                v1::notice::ReservationCreated {
                    reservation_id: "resv-3".into()
                }
            ))
        }
    );
    round_trip::<Notice, v1::Notice>(&created);

    // IDs as the members of a oneof: seven kinds of component, three of
    // endpoint, each its own number.
    let components = [
        ComponentRef::Gpu(GpuId::new(0)),
        ComponentRef::Nic(NicId::new(0)),
        ComponentRef::Node(NodeId::new(0)),
        ComponentRef::Link(LinkId::new(0)),
        ComponentRef::Switch(SwitchId::new(0)),
        ComponentRef::Plane(PlaneId::new(0)),
        ComponentRef::Domain(DomainId::new(0)),
    ];
    let wires: Vec<Vec<u8>> = components
        .iter()
        .map(round_trip::<ComponentRef, v1::ComponentRef>)
        .collect();
    let tags: Vec<u8> = (1..=7).map(|number| number << 3).collect();
    assert_eq!(
        wires,
        tags.iter().map(|tag| vec![*tag, 0]).collect::<Vec<_>>()
    );
    for component in components {
        assert_eq!(
            v1::ComponentRef::from(component),
            v1::ComponentRef::from(&component)
        );
    }
}

// ---------------------------------------------------------------------
// Mismatch: what has a default may be left out
// ---------------------------------------------------------------------

/// A message as it comes back from the core.
fn normalized<C, P>(message: P) -> P
where
    C: TryFrom<P, Error = ConvertError>,
    P: for<'a> From<&'a C>,
{
    let core = C::try_from(message).unwrap_or_else(|error| panic!("{error}"));
    P::from(&core)
}

/// `short` and `full` are one core value; `full` is how it comes back,
/// and stays.
#[track_caller]
fn fills_in<C, P>(short: P, full: P)
where
    C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug,
    P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone,
{
    assert_ne!(short, full);
    let from_short = C::try_from(short.clone()).unwrap_or_else(|error| panic!("{error}"));
    let from_full = C::try_from(full.clone()).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(from_short, from_full, "not the same core value");
    assert_eq!(normalized::<C, P>(short), full);
    // And stays as it is, round after round.
    let mut current = full.clone();
    for _ in 0..REPEATS {
        current = normalized::<C, P>(current);
        assert_eq!(current, full);
    }
    round_trip::<C, P>(&from_full);
}

#[test]
fn a_message_that_leaves_out_a_default_comes_back_with_it_written_out_and_stays() {
    // A workload with no preferences, no spares, no lifecycle policy.
    let full = v1::Workload::from(&{
        let w = samples::full_workload();
        Workload::new(
            w.id().clone(),
            w.tenant().clone(),
            w.project().clone(),
            w.queue().clone(),
            w.priority_class().clone(),
            w.kind(),
            w.role_sets().to_vec(),
            w.constraints().clone(),
            Preferences::default(),
            SparePolicy::NONE,
            LifecyclePolicy::default(),
            w.submitted_at(),
        )
        .unwrap()
    });
    assert_eq!(
        full.preferences,
        Some(v1::Preferences {
            bias: v1::PlacementBias::Pack as i32,
            preferred_domains: Vec::new(),
            max_oversubscribed_crossings: None,
        })
    );
    assert_eq!(full.spares, Some(v1::SparePolicy::default()));
    assert_eq!(full.lifecycle, Some(v1::LifecyclePolicy::default()));
    let short = v1::Workload {
        preferences: None,
        spares: None,
        lifecycle: None,
        ..full.clone()
    };
    fills_in::<Workload, _>(short, full.clone());
    // Each on its own, too.
    fills_in::<Workload, _>(
        v1::Workload {
            spares: None,
            ..full.clone()
        },
        full.clone(),
    );
    fills_in::<Workload, _>(
        v1::Workload {
            lifecycle: None,
            ..full.clone()
        },
        full.clone(),
    );
    fills_in::<Workload, _>(
        v1::Workload {
            preferences: None,
            ..full
        },
        v1::Workload::from(&Workload::try_from(short_of_preferences()).unwrap()),
    );

    // A generator with nothing said is the core's defaults, each one.
    fills_in::<FabricParams, _>(
        v1::FabricParams::default(),
        v1::FabricParams {
            nic_bandwidth_mbps: Some(400_000),
            link_bandwidth_mbps: Some(400_000),
            oversubscription_bp: Some(10_000),
            link_kind: Some(v1::LinkKind::Infiniband as i32),
        },
    );
    let h100 = Some(v1::GpuSpec::from(&samples::h100()));
    let fabric = Some(v1::FabricParams::from(&FabricParams::default()));
    fills_in::<FatTreeParams, _>(
        v1::FatTreeParams::default(),
        v1::FatTreeParams {
            k: Some(4),
            gpus_per_node: Some(1),
            gpu: h100.clone(),
            fabric,
        },
    );
    fills_in::<HgxSuperpodParams, _>(
        v1::HgxSuperpodParams::default(),
        v1::HgxSuperpodParams {
            num_sus: Some(1),
            nodes_per_su: Some(32),
            gpus_per_node: Some(8),
            pcie_switches_per_node: Some(4),
            spines_per_rail: Some(4),
            gpu: h100.clone(),
            fabric,
        },
    );
    fills_in::<Nvl72SuParams, _>(
        v1::Nvl72SuParams::default(),
        v1::Nvl72SuParams {
            num_sus: Some(1),
            racks_per_su: Some(8),
            trays_per_rack: Some(18),
            gpus_per_tray: Some(4),
            leaves_per_rail: Some(8),
            spines_per_rail: Some(4),
            cores_per_rail: Some(2),
            gpu: Some(v1::GpuSpec {
                model: Some(v1::GpuModel {
                    kind: Some(v1::gpu_model::Kind::Known(v1::KnownGpuModel::Gb200 as i32)),
                }),
                memory_mib: 196_608,
                nvlink_bandwidth_mbps: 14_400_000,
                mig_capable: true,
            }),
            fabric,
        },
    );
    fills_in::<DualPlaneParams, _>(
        v1::DualPlaneParams::default(),
        v1::DualPlaneParams {
            segments: Some(2),
            nodes_per_segment: Some(16),
            gpus_per_node: Some(8),
            aggs_per_plane: Some(2),
            gpu: h100,
            fabric,
        },
    );
    // These are the core's own defaults, not this test's.
    assert_eq!(
        FatTreeParams::try_from(v1::FatTreeParams::default()),
        Ok(FatTreeParams::default())
    );
    assert_eq!(
        HgxSuperpodParams::try_from(v1::HgxSuperpodParams::default()),
        Ok(HgxSuperpodParams::default())
    );
    assert_eq!(
        Nvl72SuParams::try_from(v1::Nvl72SuParams::default()),
        Ok(Nvl72SuParams::default())
    );
    assert_eq!(
        DualPlaneParams::try_from(v1::DualPlaneParams::default()),
        Ok(DualPlaneParams::default())
    );
    // One field said, the rest left out: what was said is kept, zero
    // included, since a zero that is said is not a field left out.
    assert_eq!(
        HgxSuperpodParams::try_from(v1::HgxSuperpodParams {
            num_sus: Some(0),
            spines_per_rail: Some(16),
            ..Default::default()
        }),
        Ok(HgxSuperpodParams {
            num_sus: 0,
            spines_per_rail: 16,
            ..Default::default()
        })
    );
    // The whole spec, from the two words a client may send.
    fills_in::<TopologySpec, _>(
        v1::TopologySpec {
            kind: Some(v1::topology_spec::Kind::Generated(v1::GeneratorSpec {
                kind: Some(v1::generator_spec::Kind::HgxSuperpod(
                    v1::HgxSuperpodParams::default(),
                )),
            })),
        },
        v1::TopologySpec::from(&TopologySpec::Generated {
            generator: GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default()),
        }),
    );
    // A link of an explicit topology with no oversubscription is 1:1.
    let link = v1::LinkSpec {
        a: "nic:n".into(),
        b: "switch:s".into(),
        kind: v1::LinkKind::Ethernet as i32,
        bandwidth_mbps: 100_000,
        oversubscription_bp: None,
    };
    fills_in::<LinkSpec, _>(
        link.clone(),
        v1::LinkSpec {
            oversubscription_bp: Some(10_000),
            ..link
        },
    );
}

/// The full workload's message without its preferences.
fn short_of_preferences() -> v1::Workload {
    let w = samples::full_workload();
    let default = Workload::new(
        w.id().clone(),
        w.tenant().clone(),
        w.project().clone(),
        w.queue().clone(),
        w.priority_class().clone(),
        w.kind(),
        w.role_sets().to_vec(),
        w.constraints().clone(),
        Preferences::default(),
        SparePolicy::NONE,
        LifecyclePolicy::default(),
        w.submitted_at(),
    )
    .unwrap();
    v1::Workload {
        preferences: None,
        ..v1::Workload::from(&default)
    }
}

#[test]
fn a_guarantee_of_zero_is_the_one_thing_that_does_not_come_back() {
    // The core tells a guarantee of zero from no guarantee; the schema
    // has one entry per model, with a number. The conversions say "no
    // guarantee" for zero, which the core reads the same way.
    let queue = |guaranteed: BTreeMap<GpuModel, u32>| {
        Queue::new(
            "q".parse().unwrap(),
            "t".parse().unwrap(),
            "p".parse().unwrap(),
            1,
            Quota::new(
                guaranteed,
                BTreeMap::from([(GpuModel::H100Sxm, 8), (GpuModel::B200, 4)]),
            )
            .unwrap(),
            vec!["normal".parse().unwrap()],
            None,
        )
        .unwrap()
    };
    let explicit = queue(BTreeMap::from([
        (GpuModel::H100Sxm, 0),
        (GpuModel::B200, 2),
    ]));
    let implicit = queue(BTreeMap::from([(GpuModel::B200, 2)]));
    assert_ne!(explicit, implicit);
    // One message for both.
    let wire = v1::Queue::from(&explicit);
    assert_eq!(wire, v1::Queue::from(&implicit));
    assert_eq!(
        wire.quota
            .iter()
            .map(|entry| (entry.guaranteed, entry.limit))
            .collect::<Vec<_>>(),
        [(0, 8), (2, 4)]
    );
    // It comes back as the one without the zero ...
    let back = Queue::try_from(wire.clone()).unwrap();
    assert_eq!(back, implicit);
    // ... which says the same of every model ...
    for model in [GpuModel::H100Sxm, GpuModel::B200, GpuModel::B300] {
        assert_eq!(
            back.quota().guaranteed_for(&model),
            explicit.quota().guaranteed_for(&model)
        );
        assert_eq!(
            back.quota().limit_for(&model),
            explicit.quota().limit_for(&model)
        );
    }
    // ... and from there on nothing changes.
    round_trip::<Queue, v1::Queue>(&back);
    assert_eq!(v1::Queue::from(&back), wire);
    // A limit of zero with no guarantee is an entry of two zeros, and
    // comes back: the model may be named, and not used.
    let zero = Queue::new(
        "q".parse().unwrap(),
        "t".parse().unwrap(),
        "p".parse().unwrap(),
        1,
        Quota::new(BTreeMap::new(), BTreeMap::from([(GpuModel::B300, 0)])).unwrap(),
        vec!["normal".parse().unwrap()],
        None,
    )
    .unwrap();
    assert_eq!(v1::Queue::from(&zero).quota.len(), 1);
    round_trip::<Queue, v1::Queue>(&zero);
}

// ---------------------------------------------------------------------
// Mismatch: bytes another encoder, or a newer schema, would send
// ---------------------------------------------------------------------

fn varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// A varint field.
fn field(number: u32, value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(number) << 3, &mut out);
    varint(value, &mut out);
    out
}

/// A length-delimited field.
fn bytes_field(number: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(u64::from(number) << 3 | 2, &mut out);
    varint(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

/// A fixed-width field: four bytes or eight.
fn fixed(number: u32, payload: &[u8]) -> Vec<u8> {
    let wire_type = match payload.len() {
        4 => 5,
        8 => 1,
        other => panic!("no fixed field of {other} bytes"),
    };
    let mut out = Vec::new();
    varint(u64::from(number) << 3 | wire_type, &mut out);
    out.extend_from_slice(payload);
    out
}

#[test]
fn bytes_in_another_order_unpacked_or_from_a_newer_schema_are_the_same_value() {
    let node = samples::full_node();
    let canonical = round_trip::<_, v1::Node>(&node);
    // Written out by hand: id 1, domain 5, GPUs 7 and 8 packed, NICs 2
    // and 3 packed.
    assert_eq!(canonical, [0x08, 1, 0x10, 5, 0x1a, 2, 7, 8, 0x22, 2, 2, 3]);
    let convert = |bytes: &[u8]| {
        topsched_model::topology::Node::try_from(v1::Node::decode(bytes).unwrap()).unwrap()
    };

    // Fields in the reverse order.
    let reversed = [
        bytes_field(4, &[2, 3]),
        bytes_field(3, &[7, 8]),
        field(2, 5),
        field(1, 1),
    ]
    .concat();
    assert_eq!(convert(&reversed), node);
    // Repeated numbers one by one, not packed, as older encoders send.
    let unpacked = [
        field(1, 1),
        field(2, 5),
        field(3, 7),
        field(3, 8),
        field(4, 2),
        field(4, 3),
    ]
    .concat();
    assert_eq!(convert(&unpacked), node);
    // A list in two packed runs.
    let split = [
        field(1, 1),
        bytes_field(3, &[7]),
        field(2, 5),
        bytes_field(3, &[8]),
        bytes_field(4, &[2, 3]),
    ]
    .concat();
    assert_eq!(convert(&split), node);
    // Fields this schema does not have, of every wire type a newer one
    // might add.
    let newer = [
        field(15, 99),
        canonical.clone(),
        bytes_field(1_000, b"from the future"),
        fixed(16, &[1, 2, 3, 4]),
        fixed(17, &[1, 2, 3, 4, 5, 6, 7, 8]),
    ]
    .concat();
    assert_eq!(convert(&newer), node);
    // A scalar sent twice: the last one counts.
    let twice = [field(1, 9), canonical.clone()].concat();
    assert_eq!(convert(&twice), node);
    // Varints longer than they need to be.
    let padded = [vec![0x08, 0x81, 0x80, 0x00], canonical[2..].to_vec()].concat();
    assert_eq!(convert(&padded), node);

    // Whatever came in, what goes out is the one encoding.
    for bytes in [reversed, unpacked, split, newer, twice, padded] {
        let back = v1::Node::from(&convert(&bytes));
        for _ in 0..REPEATS {
            assert_eq!(back.encode_to_vec(), canonical);
        }
    }

    // A nested message sent in two parts is merged, as protobuf says:
    // the spec of a GPU, its memory in one part and its model in another.
    let gpu = samples::full_gpu();
    let wire = v1::Gpu::from(&gpu);
    let spec = wire.spec.clone().unwrap();
    let model_only = v1::GpuSpec {
        model: spec.model,
        ..Default::default()
    };
    let rest = v1::GpuSpec {
        model: None,
        ..spec
    };
    let without_spec = v1::Gpu {
        spec: None,
        ..wire.clone()
    };
    let in_parts = [
        bytes_field(3, &rest.encode_to_vec()),
        without_spec.encode_to_vec(),
        bytes_field(3, &model_only.encode_to_vec()),
    ]
    .concat();
    assert_eq!(
        Gpu::try_from(v1::Gpu::decode(in_parts.as_slice()).unwrap()),
        Ok(gpu)
    );
}

// ---------------------------------------------------------------------
// The functions that are not From and TryFrom
// ---------------------------------------------------------------------

#[test]
fn a_submission_is_taken_in_at_the_servers_time_and_is_otherwise_the_workload() {
    let workload = samples::full_workload();
    let mut wire = v1::Workload::from(&workload);
    // Whatever the client wrote.
    for claimed in [0, 1, NOW, u64::MAX] {
        wire.submitted_at_ms = claimed;
        let now = at(NOW + 5_000);
        let taken = workload_from_submission(wire.clone(), now).unwrap();
        assert_eq!(taken.submitted_at(), now);
        // Nothing else differs: the spec is the one submitted.
        assert_eq!(taken.spec_hash(), workload.spec_hash());
        let mut expected = v1::Workload::from(&workload);
        expected.submitted_at_ms = NOW + 5_000;
        assert_eq!(v1::Workload::from(&taken), expected);
        // The plain conversion keeps what was written.
        assert_eq!(
            Workload::try_from(wire.clone()).unwrap().submitted_at(),
            at(claimed)
        );
    }
    // What is wrong with a submission is wrong with it at any time.
    wire.role_sets.clear();
    let error = workload_from_submission(wire.clone(), at(NOW)).unwrap_err();
    assert_eq!(Workload::try_from(wire).unwrap_err(), error);
    assert_eq!(error.path(), "role_sets");
}

#[test]
fn a_topology_is_summed_up_as_it_is() {
    let hgx =
        generators::generate(&GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default())).unwrap();
    let level = |level: v1::TopologyLevel, count| v1::LevelCount {
        level: level as i32,
        count,
    };
    let known = |model: v1::KnownGpuModel| {
        Some(v1::GpuModel {
            kind: Some(v1::gpu_model::Kind::Known(model as i32)),
        })
    };
    // One scalable unit of 32 nodes of 8 GPUs, by hand.
    assert_eq!(
        topology_summary(&hgx),
        v1::TopologySummary {
            domain_count: 194,
            node_count: 32,
            gpu_count: 256,
            nic_count: 256,
            switch_count: 40,
            link_count: 288,
            levels: vec![
                level(v1::TopologyLevel::Site, 1),
                level(v1::TopologyLevel::Leaf, 1),
                level(v1::TopologyLevel::NvlinkDomain, 32),
                level(v1::TopologyLevel::Node, 32),
                level(v1::TopologyLevel::PcieSwitch, 128),
            ],
            gpu_models: vec![v1::GpuModelCount {
                model: known(v1::KnownGpuModel::H100Sxm),
                count: 256
            }],
        }
    );

    // Any topology: the summary is the topology's own counts, the levels
    // from the widest to the narrowest and adding up, and the models
    // adding up.
    let other = GpuSpec::new(GpuModel::other("mi300x").unwrap(), 196_608, 0, false).unwrap();
    let specs = [
        GeneratorSpec::Nvl72Su(Nvl72SuParams::default()),
        GeneratorSpec::DualPlane(DualPlaneParams::default()),
        GeneratorSpec::FatTree(FatTreeParams {
            gpu: other,
            ..Default::default()
        }),
    ];
    for spec in specs {
        let topology = generators::generate(&spec).unwrap();
        let summary = topology_summary(&topology);
        assert_eq!(summary.domain_count as usize, topology.domain_count());
        assert_eq!(summary.node_count as usize, topology.node_count());
        assert_eq!(summary.gpu_count as usize, topology.gpu_count());
        assert_eq!(summary.nic_count as usize, topology.nic_count());
        assert_eq!(summary.switch_count as usize, topology.switch_count());
        assert_eq!(summary.link_count as usize, topology.link_count());
        let levels: Vec<i32> = summary.levels.iter().map(|entry| entry.level).collect();
        assert!(
            levels.windows(2).all(|pair| pair[0] < pair[1]),
            "{levels:?}"
        );
        assert!(summary.levels.iter().all(|entry| entry.count > 0));
        assert_eq!(
            summary.levels.iter().map(|entry| entry.count).sum::<u32>(),
            summary.domain_count
        );
        for entry in &summary.levels {
            let level =
                TopologyLevel::try_from(v1::TopologyLevel::try_from(entry.level).unwrap()).unwrap();
            assert_eq!(entry.count as usize, topology.domains_at(level).len());
        }
        assert_eq!(
            summary
                .gpu_models
                .iter()
                .map(|entry| entry.count)
                .sum::<u32>(),
            summary.gpu_count
        );
        // Each model once, in the order models sort: it converts back as
        // a sorted list of the core's models.
        let models: Vec<GpuModel> = summary
            .gpu_models
            .iter()
            .map(|entry| GpuModel::try_from(entry.model.clone().unwrap()).unwrap())
            .collect();
        assert!(models.windows(2).all(|pair| pair[0] < pair[1]));
        // The same every time.
        assert_eq!(
            topology_summary(&topology).encode_to_vec(),
            summary.encode_to_vec()
        );

        // Every domain, as the API shows it, is the core's domain.
        for domain in topology.domains() {
            let view = domain_view(&topology, domain.id()).expect("a domain of the topology");
            assert_eq!(view, v1::Domain::from(domain));
            assert_eq!(Domain::try_from(view).as_ref(), Ok(domain));
        }
        let root = domain_view(&topology, topology.root()).unwrap();
        assert_eq!(root.level, v1::TopologyLevel::Site as i32);
        assert_eq!(root.parent_id, None);
        let past = DomainId::new(topology.domain_count() as u32);
        assert_eq!(domain_view(&topology, past), None);
        assert_eq!(domain_view(&topology, DomainId::new(u32::MAX)), None);
    }
}

#[test]
fn a_notice_goes_out_with_its_numbers_and_comes_back_with_them() {
    let mut rng = Rng::new(11);
    let mut seen = BTreeSet::new();
    for _ in 0..200 {
        let notice = samples::notice(&mut rng);
        let (cycle, seq, index) = (rng.u64(), rng.u32(), rng.u32());
        let event = v1::NoticeEvent::from((cycle, seq, index, &notice));
        assert_eq!(
            event,
            v1::NoticeEvent {
                cycle,
                seq,
                index,
                notice: Some(v1::Notice::from(&notice)),
            }
        );
        let bytes = event.encode_to_vec();
        for _ in 0..REPEATS {
            assert_eq!(
                v1::NoticeEvent::from((cycle, seq, index, &notice)).encode_to_vec(),
                bytes
            );
        }
        let decoded = v1::NoticeEvent::decode(bytes.as_slice()).unwrap();
        let back = <(u64, u32, u32, Notice)>::try_from(decoded).unwrap();
        assert_eq!(back, (cycle, seq, index, notice.clone()));
        // Round again.
        let (cycle, seq, index, notice) = back;
        assert_eq!(
            v1::NoticeEvent::from((cycle, seq, index, &notice)).encode_to_vec(),
            bytes
        );
        let kind = format!("{notice:?}");
        seen.insert(kind.split([' ', '(']).next().unwrap().to_owned());
    }
    assert_eq!(seen.len(), 6, "every kind of notice");
}

// ---------------------------------------------------------------------
// Golden messages: which field is which
// ---------------------------------------------------------------------

fn known(model: v1::KnownGpuModel) -> v1::GpuModel {
    v1::GpuModel {
        kind: Some(v1::gpu_model::Kind::Known(model as i32)),
    }
}

fn by_id(id: u32) -> v1::DomainSelector {
    v1::DomainSelector {
        kind: Some(v1::domain_selector::Kind::ById(id)),
    }
}

fn by_rack() -> v1::DomainSelector {
    v1::DomainSelector {
        kind: Some(v1::domain_selector::Kind::ByLabel(v1::LabelSelector {
            level: v1::TopologyLevel::Leaf as i32,
            key: "rack".into(),
            value: "r12".into(),
        })),
    }
}

/// `value` is `golden` on the wire, and `golden` is `value` in the core.
#[track_caller]
fn golden<C, P>(value: &C, golden: P)
where
    C: TryFrom<P, Error = ConvertError> + PartialEq + fmt::Debug,
    P: for<'a> From<&'a C> + Message + Default + PartialEq + fmt::Debug + Clone,
{
    assert_eq!(P::from(value), golden);
    assert_eq!(C::try_from(golden).as_ref(), Ok(value));
    round_trip::<C, P>(value);
}

#[test]
fn a_workload_is_this_message_field_for_field() {
    let comm = v1::CommProfile {
        entries: vec![
            v1::CommEntry {
                dim: v1::ParallelDim::Tensor as i32,
                collective: v1::Collective::AllReduce as i32,
                bytes_per_step: 1 << 20,
            },
            v1::CommEntry {
                dim: v1::ParallelDim::Data as i32,
                collective: v1::Collective::AllReduce as i32,
                bytes_per_step: 1 << 30,
            },
        ],
    };
    let shape = v1::ParallelismShape {
        tp: 2,
        pp: 1,
        dp: 2,
        ep: 1,
        cp: 1,
    };
    golden(
        &samples::full_workload(),
        v1::Workload {
            id: "train-llm".into(),
            tenant_id: "acme".into(),
            project_id: "research".into(),
            queue_id: "training".into(),
            priority_class: "normal".into(),
            kind: v1::WorkloadKind::Training as i32,
            role_sets: vec![
                v1::RoleSet {
                    name: "worker".into(),
                    replicas: 2,
                    gpus_per_replica: 2,
                    shape: Some(shape),
                    comm: Some(comm.clone()),
                },
                v1::RoleSet {
                    name: "ps".into(),
                    replicas: 1,
                    gpus_per_replica: 4,
                    shape: Some(shape),
                    comm: Some(comm),
                },
            ],
            constraints: Some(v1::Constraints {
                gpu: Some(v1::GpuSelector {
                    kind: Some(v1::gpu_selector::Kind::AnyOf(v1::GpuModelSet {
                        models: vec![
                            known(v1::KnownGpuModel::H100Sxm),
                            known(v1::KnownGpuModel::H200Sxm),
                        ],
                    })),
                }),
                slice: Some(v1::GpuSlice {
                    kind: Some(v1::gpu_slice::Kind::Mig(v1::MigProfile {
                        name: "1g.10gb".into(),
                        compute_slices: 1,
                        memory_mib: 10_240,
                    })),
                }),
                require_domains: vec![by_id(4), by_rack()],
                forbid_domains: vec![by_id(8), by_id(9)],
                plane_id: Some(1),
                isolation: v1::IsolationLevel::Shared as i32,
                spread_across: Some(v1::TopologyLevel::Node as i32),
                min_firmware: Some("535.104".into()),
            }),
            preferences: Some(v1::Preferences {
                bias: v1::PlacementBias::Spread as i32,
                preferred_domains: vec![by_id(5), by_rack()],
                max_oversubscribed_crossings: Some(2),
            }),
            spares: Some(v1::SparePolicy {
                spares_per: Some(1),
                per_gpus: Some(64),
            }),
            lifecycle: Some(v1::LifecyclePolicy {
                preemptible: true,
                checkpoint_grace_ms: 60_000,
                min_replicas: Some(1),
                max_replicas: Some(4),
                expected_runtime_ms: Some(3_600_000),
            }),
            submitted_at_ms: NOW,
        },
    );
}

#[test]
fn the_topology_types_are_these_messages_field_for_field() {
    let h100 = v1::GpuSpec {
        model: Some(known(v1::KnownGpuModel::H100Sxm)),
        memory_mib: 81_920,
        nvlink_bandwidth_mbps: 7_200_000,
        mig_capable: true,
    };
    golden(&samples::h100(), h100.clone());
    golden(
        &samples::full_domain(),
        v1::Domain {
            id: 3,
            level: v1::TopologyLevel::Leaf as i32,
            parent_id: Some(1),
            name: "leaf0".into(),
            labels: vec![
                v1::Label {
                    key: "rack".into(),
                    value: "r12".into(),
                },
                v1::Label {
                    key: "zone".into(),
                    value: "a".into(),
                },
            ],
        },
    );
    golden(
        &samples::full_gpu(),
        v1::Gpu {
            id: 7,
            node_id: 1,
            spec: Some(h100.clone()),
            nvlink_domain_id: 4,
            pcie_switch_id: 6,
            numa_node: 1,
        },
    );
    golden(
        &samples::full_nic(),
        v1::Nic {
            id: 2,
            node_id: 1,
            rail_id: 3,
            plane_id: 1,
            pcie_switch_id: 6,
            numa_node: 1,
            bandwidth_mbps: 400_000,
        },
    );
    // Every field its own number, so that none can stand in for another.
    let nic = Nic::new(
        NicId::new(11),
        NodeId::new(12),
        RailId::new(13),
        PlaneId::new(14),
        DomainId::new(15),
        16,
        17,
    )
    .unwrap();
    golden(
        &nic,
        v1::Nic {
            id: 11,
            node_id: 12,
            rail_id: 13,
            plane_id: 14,
            pcie_switch_id: 15,
            numa_node: 16,
            bandwidth_mbps: 17,
        },
    );
    golden(
        &samples::full_node(),
        v1::Node {
            id: 1,
            domain_id: 5,
            gpu_ids: vec![7, 8],
            nic_ids: vec![2, 3],
        },
    );
    golden(
        &Switch {
            id: SwitchId::new(3),
            role: topsched_model::topology::SwitchRole::NvSwitch,
            plane: Some(PlaneId::new(1)),
            domain: DomainId::new(2),
        },
        v1::Switch {
            id: 3,
            role: v1::SwitchRole::Nvswitch as i32,
            plane_id: Some(1),
            domain_id: 2,
        },
    );
    golden(
        &samples::full_link(),
        v1::Link {
            id: 4,
            a: Some(v1::Endpoint {
                kind: Some(v1::endpoint::Kind::NicId(2)),
            }),
            b: Some(v1::Endpoint {
                kind: Some(v1::endpoint::Kind::SwitchId(3)),
            }),
            kind: v1::LinkKind::Infiniband as i32,
            bandwidth_mbps: 400_000,
            oversubscription_bp: 20_000,
        },
    );
    golden(
        &samples::full_health_record(),
        v1::HealthRecord {
            component: Some(v1::ComponentRef {
                kind: Some(v1::component_ref::Kind::GpuId(7)),
            }),
            state: v1::HealthState::Suspect as i32,
            risk: 250,
            reasons: vec!["ecc errors".into(), "xid 79".into()],
            since_ms: NOW,
        },
    );

    // The specs: every number different from every other.
    let fabric = FabricParams {
        nic_bandwidth_mbps: 1,
        link_bandwidth_mbps: 2,
        oversubscription_bp: 3,
        link_kind: topsched_model::topology::LinkKind::Ethernet,
    };
    let fabric_wire = v1::FabricParams {
        nic_bandwidth_mbps: Some(1),
        link_bandwidth_mbps: Some(2),
        oversubscription_bp: Some(3),
        link_kind: Some(v1::LinkKind::Ethernet as i32),
    };
    golden(&fabric, fabric_wire);
    golden(
        &FatTreeParams {
            k: 11,
            gpus_per_node: 12,
            gpu: samples::h100(),
            fabric,
        },
        v1::FatTreeParams {
            k: Some(11),
            gpus_per_node: Some(12),
            gpu: Some(h100.clone()),
            fabric: Some(fabric_wire),
        },
    );
    golden(
        &HgxSuperpodParams {
            num_sus: 21,
            nodes_per_su: 22,
            gpus_per_node: 23,
            pcie_switches_per_node: 24,
            spines_per_rail: 25,
            gpu: samples::h100(),
            fabric,
        },
        v1::HgxSuperpodParams {
            num_sus: Some(21),
            nodes_per_su: Some(22),
            gpus_per_node: Some(23),
            pcie_switches_per_node: Some(24),
            spines_per_rail: Some(25),
            gpu: Some(h100.clone()),
            fabric: Some(fabric_wire),
        },
    );
    golden(
        &Nvl72SuParams {
            num_sus: 31,
            racks_per_su: 32,
            trays_per_rack: 33,
            gpus_per_tray: 34,
            leaves_per_rail: 35,
            spines_per_rail: 36,
            cores_per_rail: 37,
            gpu: samples::h100(),
            fabric,
        },
        v1::Nvl72SuParams {
            num_sus: Some(31),
            racks_per_su: Some(32),
            trays_per_rack: Some(33),
            gpus_per_tray: Some(34),
            leaves_per_rail: Some(35),
            spines_per_rail: Some(36),
            cores_per_rail: Some(37),
            gpu: Some(h100.clone()),
            fabric: Some(fabric_wire),
        },
    );
    golden(
        &DualPlaneParams {
            segments: 41,
            nodes_per_segment: 42,
            gpus_per_node: 43,
            aggs_per_plane: 44,
            gpu: samples::h100(),
            fabric,
        },
        v1::DualPlaneParams {
            segments: Some(41),
            nodes_per_segment: Some(42),
            gpus_per_node: Some(43),
            aggs_per_plane: Some(44),
            gpu: Some(h100.clone()),
            fabric: Some(fabric_wire),
        },
    );
    let gpu_entry = |name: &str, numa_node| v1::GpuSpecEntry {
        name: Some(name.into()),
        node: "node0".into(),
        spec: Some(h100.clone()),
        nvlink_domain: "nvl0".into(),
        pcie_switch: "node0/pcie0".into(),
        numa_node,
    };
    golden(
        &samples::full_explicit_topology(),
        v1::TopologySpec {
            kind: Some(v1::topology_spec::Kind::Explicit(v1::ExplicitTopology {
                domains: vec![
                    v1::DomainSpec {
                        name: "site".into(),
                        level: v1::TopologyLevel::Site as i32,
                        parent: None,
                        labels: Vec::new(),
                    },
                    v1::DomainSpec {
                        name: "leaf0".into(),
                        level: v1::TopologyLevel::Leaf as i32,
                        parent: Some("site".into()),
                        labels: vec![
                            v1::Label {
                                key: "rack".into(),
                                value: "r12".into(),
                            },
                            v1::Label {
                                key: "zone".into(),
                                value: "a".into(),
                            },
                        ],
                    },
                ],
                nodes: vec![v1::NodeSpec {
                    name: "node0".into(),
                    domain: "node0".into(),
                }],
                gpus: vec![gpu_entry("gpu0", 0), gpu_entry("gpu1", 1)],
                nics: vec![v1::NicSpec {
                    name: "nic0".into(),
                    node: "node0".into(),
                    rail: 3,
                    plane: 1,
                    pcie_switch: "node0/pcie0".into(),
                    numa_node: 1,
                    bandwidth_mbps: 400_000,
                }],
                switches: vec![v1::SwitchSpec {
                    name: "leaf0-sw".into(),
                    role: v1::SwitchRole::Leaf as i32,
                    plane: Some(1),
                    domain: "leaf0".into(),
                }],
                links: vec![v1::LinkSpec {
                    a: "nic:nic0".into(),
                    b: "switch:leaf0-sw".into(),
                    kind: v1::LinkKind::Infiniband as i32,
                    bandwidth_mbps: 400_000,
                    oversubscription_bp: Some(20_000),
                }],
            })),
        },
    );
}

#[test]
fn the_tenancy_types_are_these_messages_field_for_field() {
    golden(
        &samples::full_queue(),
        v1::Queue {
            id: "training".into(),
            tenant_id: "acme".into(),
            project_id: "research".into(),
            fair_share_weight: 10,
            // In the order models sort: the H100 before the B200.
            quota: vec![
                v1::QuotaEntry {
                    model: Some(known(v1::KnownGpuModel::H100Sxm)),
                    guaranteed: 64,
                    limit: 128,
                },
                v1::QuotaEntry {
                    model: Some(known(v1::KnownGpuModel::B200)),
                    guaranteed: 8,
                    limit: 16,
                },
            ],
            allowed_priority_classes: vec!["high".into(), "normal".into()],
            cohort: Some("pool".into()),
        },
    );
    golden(
        &topsched_model::tenancy::Tenant {
            id: "acme".parse().unwrap(),
            display_name: "ACME Corp.".into(),
        },
        v1::Tenant {
            id: "acme".into(),
            display_name: "ACME Corp.".into(),
        },
    );
    golden(
        &topsched_model::tenancy::Project {
            id: "research".parse().unwrap(),
            tenant: "acme".parse().unwrap(),
        },
        v1::Project {
            id: "research".into(),
            tenant_id: "acme".into(),
        },
    );
    golden(
        &topsched_model::tenancy::PriorityClass {
            name: "high".parse().unwrap(),
            value: -7,
            preemptible: false,
            can_preempt: true,
        },
        v1::PriorityClass {
            name: "high".into(),
            value: -7,
            preemptible: false,
            can_preempt: true,
        },
    );
}

#[test]
fn the_state_types_are_these_messages_field_for_field() {
    let rank = |rank, gpu_id, nic_id| v1::RankAssignment {
        rank,
        role: "worker".into(),
        gpu_id,
        nic_id: Some(nic_id),
    };
    golden(
        &samples::full_allocation(),
        v1::Allocation {
            id: "alloc-7".into(),
            workload_id: "train-llm".into(),
            attempt: 2,
            epoch: 5,
            ranks: vec![rank(0, 7, 2), rank(1, 8, 3), rank(2, 16, 4), rank(3, 17, 5)],
            partitions: vec![
                v1::PartitionClaim {
                    nvlink_domain_id: 4,
                    gpu_ids: vec![7, 8],
                },
                v1::PartitionClaim {
                    nvlink_domain_id: 5,
                    gpu_ids: vec![16, 17],
                },
            ],
            isolation: Some(v1::IsolationClaim {
                kind: Some(v1::isolation_claim::Kind::IbPkey(0x8001)),
            }),
            bandwidth: vec![
                v1::BandwidthReservation {
                    link_id: 4,
                    mbps: 100_000,
                },
                v1::BandwidthReservation {
                    link_id: 9,
                    mbps: 50_000,
                },
            ],
            spares: vec![20, 21],
            state: v1::AllocationState::Running as i32,
        },
    );
    golden(
        &samples::full_reservation(),
        v1::Reservation {
            id: "resv-3".into(),
            workload_id: "train-llm".into(),
            claims: vec![
                v1::DomainClaim {
                    domain_id: 4,
                    gpus: 8,
                },
                v1::DomainClaim {
                    domain_id: 5,
                    gpus: 16,
                },
            ],
            created_at_ms: NOW,
            expected_start_ms: NOW + 600_000,
            expires_at_ms: NOW + 1_200_000,
            state: v1::ReservationState::Active as i32,
        },
    );
    golden(
        &topsched_model::reservation::BackfillWindow {
            domain: DomainId::new(4),
            free_until: at(NOW),
            gpus: 8,
        },
        v1::BackfillWindow {
            domain_id: 4,
            free_until_ms: NOW,
            gpus: 8,
        },
    );
    let reason = v1::Reason {
        code: v1::ReasonCode::NoNvlinkDomainFits as i32,
        level: Some(v1::TopologyLevel::NvlinkDomain as i32),
        domain_id: Some(4),
        detail: "72 asked, 64 free".into(),
        count: 3,
    };
    golden(&samples::full_reason(), reason.clone());
    golden(
        &samples::full_decision_record(),
        v1::DecisionRecord {
            cycle: 41,
            revision: 1_207,
            policy_fingerprint: 0x5eed,
            workload_id: Some("train-llm".into()),
            kind: v1::DecisionKind::Pending as i32,
            admission: Some("admitted: within quota".into()),
            scope_domain_id: Some(4),
            score: Some(v1::ScoreBreakdown {
                terms: vec![
                    v1::ScoreTermValue {
                        term: v1::ScoreTerm::Hops as i32,
                        value: 4,
                    },
                    v1::ScoreTermValue {
                        term: v1::ScoreTerm::Fragmentation as i32,
                        value: 2,
                    },
                ],
                // 4 × 10 + 2 × 5.
                total: 50,
            }),
            top_reasons: vec![
                reason.clone(),
                v1::Reason {
                    code: v1::ReasonCode::QuotaExceeded as i32,
                    level: None,
                    domain_id: None,
                    detail: String::new(),
                    count: 1,
                },
            ],
            notes: vec!["tried the fast path".into()],
        },
    );

    // The signals and notices whose fields could stand in for each
    // other.
    golden(
        &Signal::AdmissionCheck {
            workload: "train-llm".parse().unwrap(),
            check: "budget".into(),
            state: CheckState::Ready,
        },
        v1::Signal {
            kind: Some(v1::signal::Kind::AdmissionCheck(
                v1::signal::AdmissionCheck {
                    workload_id: "train-llm".into(),
                    check: "budget".into(),
                    state: Some(v1::CheckState {
                        kind: Some(v1::check_state::Kind::Ready(v1::check_state::Ready {})),
                    }),
                },
            )),
        },
    );
    golden(
        &Signal::SpareSwap {
            allocation: "alloc-7".parse().unwrap(),
            failed_gpu: GpuId::new(7),
        },
        v1::Signal {
            kind: Some(v1::signal::Kind::SpareSwap(v1::signal::SpareSwap {
                allocation_id: "alloc-7".into(),
                failed_gpu_id: 7,
            })),
        },
    );
    golden(
        &Signal::FabricFailed {
            allocation: "alloc-7".parse().unwrap(),
            detail: "pkey table full".into(),
        },
        v1::Signal {
            kind: Some(v1::signal::Kind::FabricFailed(v1::signal::FabricFailed {
                allocation_id: "alloc-7".into(),
                detail: "pkey table full".into(),
            })),
        },
    );
    golden(
        &Notice::PreemptRequested {
            victim: "batch-9".parse().unwrap(),
            allocation: "alloc-7".parse().unwrap(),
            requester: "train-llm".parse().unwrap(),
            deadline: at(NOW + 60_000),
        },
        v1::Notice {
            kind: Some(v1::notice::Kind::PreemptRequested(
                v1::notice::PreemptRequested {
                    victim_id: "batch-9".into(),
                    allocation_id: "alloc-7".into(),
                    requester_id: "train-llm".into(),
                    deadline_ms: NOW + 60_000,
                },
            )),
        },
    );
    golden(
        &Notice::RebindRequired {
            allocation: "alloc-7".parse().unwrap(),
            added: vec![GpuId::new(9), GpuId::new(3)],
            removed: vec![GpuId::new(7)],
        },
        v1::Notice {
            kind: Some(v1::notice::Kind::RebindRequired(
                v1::notice::RebindRequired {
                    allocation_id: "alloc-7".into(),
                    // As the core has them: not sorted.
                    added: vec![9, 3],
                    removed: vec![7],
                },
            )),
        },
    );
    golden(
        &Notice::CheckpointRequested {
            workload: "batch-9".parse().unwrap(),
            deadline: at(NOW + 60_000),
            reason: samples::full_reason(),
        },
        v1::Notice {
            kind: Some(v1::notice::Kind::CheckpointRequested(
                v1::notice::CheckpointRequested {
                    workload_id: "batch-9".into(),
                    deadline_ms: NOW + 60_000,
                    reason: Some(reason),
                },
            )),
        },
    );
    golden(
        &Notice::Warning {
            code: "unknown-allocation".into(),
            detail: "a signal named alloc-0".into(),
        },
        v1::Notice {
            kind: Some(v1::notice::Kind::Warning(v1::notice::Warning {
                code: "unknown-allocation".into(),
                detail: "a signal named alloc-0".into(),
            })),
        },
    );
}

#[test]
fn a_timestamp_is_its_milliseconds() {
    // No Timestamp message, no seconds and nanos: the number itself.
    for millis in [0, 1, NOW, u64::MAX] {
        let reservation = topsched_model::reservation::BackfillWindow {
            domain: DomainId::new(0),
            free_until: Timestamp::from_millis(millis),
            gpus: 0,
        };
        assert_eq!(v1::BackfillWindow::from(&reservation).free_until_ms, millis);
        round_trip::<_, v1::BackfillWindow>(&reservation);
    }
}
