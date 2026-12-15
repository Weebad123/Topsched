//! The store's schema against the real things it holds: the model's
//! workloads, allocations, reservations, health records, queues,
//! tenants, priority classes, the cycle's carried state and policies,
//! and the topology's specs.
//!
//! Each gets its key, is encoded in both formats, read back and
//! measured, and the transaction that would commit it is checked
//! against the default limits.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

use serde::de::DeserializeOwned;
use serde::Serialize;
use topsched_core::model::allocation::RankAssignment;
use topsched_core::model::health::RiskScore;
use topsched_core::model::reservation::DomainClaim;
use topsched_core::prelude::*;
use topsched_store::codec::{
    AnyCodec, Codec, Envelope, Format, JsonCodec, PostcardCodec, SCHEMA_V1,
};
use topsched_store::keys::{prefix, prefix_end, Key, KeyKind};
use topsched_store::txn::{Compare, Op, TxnRequest};
use topsched_store::{StoreError, StoreLimits};

fn workload() -> Workload {
    let shape = ParallelismShape::new(8, 1, 8, 1, 1).unwrap();
    Workload::new(
        "train-llm".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        "training".parse().unwrap(),
        "normal".parse().unwrap(),
        WorkloadKind::Training,
        vec![RoleSet::new("worker", 8, 8, Some(shape), None).unwrap()],
        Constraints::for_gpu(GpuSelector::Model(GpuModel::H100Sxm)),
        Preferences::default(),
        SparePolicy::new(Some((1, 32))).unwrap(),
        LifecyclePolicy::default(),
        Timestamp::from_millis(1_765_152_000_000),
    )
    .unwrap()
}

/// An allocation of `workload` on GPUs `0..gpus`.
fn allocation(gpus: u32) -> Allocation {
    let ranks = (0..gpus)
        .map(|rank| RankAssignment {
            rank,
            role: "worker".into(),
            gpu: GpuId::new(rank),
            nic: None,
        })
        .collect();
    Allocation::new(
        "alloc-train-llm".parse().unwrap(),
        "train-llm".parse().unwrap(),
        Attempt::new(1),
        Epoch::new(3),
        ranks,
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
        AllocationState::ALL[0],
    )
    .unwrap()
}

fn reservation() -> Reservation {
    Reservation::new(
        "resv-train-llm".parse().unwrap(),
        "train-llm".parse().unwrap(),
        vec![DomainClaim::new(DomainId::new(4), 64).unwrap()],
        Timestamp::from_millis(1_000),
        Timestamp::from_millis(2_000),
        Timestamp::from_millis(3_000),
        ReservationState::Active,
    )
    .unwrap()
}

fn health() -> HealthRecord {
    HealthRecord::new(
        ComponentRef::Gpu(GpuId::new(7)),
        HealthState::ALL[1],
        RiskScore::new(250).unwrap(),
        vec!["xid-79".into(), "ecc-errors".into()],
        Timestamp::from_millis(5_000),
    )
}

fn queue() -> Queue {
    let quota = BTreeMap::from([(GpuModel::H100Sxm, 256)]);
    Queue::new(
        "training".parse().unwrap(),
        "acme".parse().unwrap(),
        "research".parse().unwrap(),
        3,
        Quota::new(quota.clone(), quota).unwrap(),
        vec!["normal".parse().unwrap()],
        Some("gpu-pool".into()),
    )
    .unwrap()
}

fn tenant() -> Tenant {
    Tenant {
        id: "acme".parse().unwrap(),
        display_name: "ACME Research".into(),
    }
}

fn class() -> PriorityClass {
    PriorityClass {
        name: "normal".parse().unwrap(),
        value: 100,
        preemptible: true,
        can_preempt: false,
    }
}

fn carry() -> CarryState {
    let mut carry = CarryState {
        cycle_counter: 41,
        ..CarryState::default()
    };
    carry.deadlines.insert(
        "alloc-train-llm".parse().unwrap(),
        (AllocationState::ALL[0], Timestamp::from_millis(9_000)),
    );
    carry
        .stop_deadlines
        .insert("train-llm".parse().unwrap(), Timestamp::from_millis(9_500));
    carry
        .requeue_on_release
        .insert("train-llm".parse().unwrap());
    carry
}

/// One measurement: a stored value's key and its size in each format.
struct Measured {
    key: Key,
    json: usize,
    postcard: usize,
}

/// Encodes `value` in both formats, reads each back with every codec
/// that should read it, and measures.
fn store<T>(key: Key, value: &T) -> Measured
where
    T: Serialize + DeserializeOwned + PartialEq + Debug,
{
    let json = JsonCodec.encode(value, SCHEMA_V1).unwrap();
    let postcard = PostcardCodec.encode(value, SCHEMA_V1).unwrap();
    for (bytes, format) in [(&json, Format::Json), (&postcard, Format::Postcard)] {
        let envelope = Envelope::parse(bytes).unwrap();
        assert_eq!(
            (envelope.format, envelope.schema_version),
            (format, SCHEMA_V1)
        );
        // Either default of the any-codec reads either format.
        for default in Format::ALL {
            let (back, schema): (T, u16) = AnyCodec::new(default).decode(bytes).unwrap();
            assert_eq!(&back, value, "{key} as {format}");
            assert_eq!(schema, SCHEMA_V1);
        }
        let back: T = AnyCodec::default().decode_as(bytes, SCHEMA_V1).unwrap();
        assert_eq!(&back, value);
        assert!(matches!(
            AnyCodec::default().decode_as::<T>(bytes, 2),
            Err(StoreError::Codec(text)) if text.starts_with("schema mismatch")
        ));
    }
    assert_eq!(JsonCodec.decode::<T>(&json).unwrap().0, *value);
    assert_eq!(PostcardCodec.decode::<T>(&postcard).unwrap().0, *value);
    assert!(matches!(
        JsonCodec.decode::<T>(&postcard),
        Err(StoreError::Codec(_))
    ));
    assert!(matches!(
        PostcardCodec.decode::<T>(&json),
        Err(StoreError::Codec(_))
    ));
    // One value, one encoding.
    assert_eq!(JsonCodec.encode(value, SCHEMA_V1).unwrap(), json);
    assert_eq!(PostcardCodec.encode(value, SCHEMA_V1).unwrap(), postcard);
    // And it fits in a store with the default limits.
    TxnRequest::put_if_missing(&key, json.clone())
        .validate(&StoreLimits::default())
        .unwrap();
    Measured {
        key,
        json: json.len(),
        postcard: postcard.len(),
    }
}

/// Every type the runtime stores goes through both codecs unchanged,
/// under a key of its kind. Measures the size of each in each format;
/// run with `--nocapture` to see the table.
#[test]
fn every_stored_type_round_trips_in_both_formats() {
    let policy = PolicyConfig::default();
    let measured = vec![
        store(Key::workload(workload().id()), &workload()),
        store(Key::allocation(allocation(64).id()), &allocation(64)),
        store(Key::reservation(reservation().id()), &reservation()),
        store(Key::health(&health().component()), &health()),
        store(Key::queue(queue().id()), &queue()),
        store(Key::tenant(&tenant().id), &tenant()),
        store(Key::priority_class(&class().name), &class()),
        store(Key::carry(), &carry()),
        store(Key::policy(&policy.name, policy.version).unwrap(), &policy),
        store(Key::gpu_claim(GpuId::new(7)), allocation(64).id()),
        store(Key::leader("scheduler").unwrap(), &Epoch::new(3)),
        store(Key::meta("schema-version").unwrap(), &SCHEMA_V1),
    ];

    println!(
        "{:<44} {:>8} {:>9} {:>6}",
        "key", "json", "postcard", "ratio"
    );
    for m in &measured {
        println!(
            "{:<44} {:>8} {:>9} {:>5.1}x",
            m.key.to_string(),
            m.json,
            m.postcard,
            m.json as f64 / m.postcard as f64
        );
        assert!(m.postcard <= m.json, "{}: postcard is the larger", m.key);
        assert!(m.json > Envelope::HEADER_LEN);
    }
    let (json, postcard) = measured
        .iter()
        .fold((0, 0), |(j, p), m| (j + m.json, p + m.postcard));
    println!(
        "{:<44} {json:>8} {postcard:>9} {:>5.1}x",
        "total",
        json as f64 / postcard as f64
    );
    // Over the whole set postcard takes less than a third of JSON.
    assert!(postcard * 3 < json, "{postcard} against {json}");

    // Every kind but the topology, which is below, was stored.
    let kinds: BTreeSet<KeyKind> = measured.iter().map(|m| m.key.kind()).collect();
    let missing: Vec<KeyKind> = KeyKind::ALL
        .into_iter()
        .filter(|kind| !kinds.contains(kind))
        .collect();
    assert_eq!(missing, [KeyKind::Topology]);
}

/// The topology's spec is tagged by a field, which postcard cannot read
/// back. It is stored as JSON; postcard refuses it on the way out
/// rather than handing back something else.
#[test]
fn a_topology_spec_is_stored_as_json() {
    let spec = GeneratorSpec::HgxSuperpod(HgxSuperpodParams::default());
    let key = Key::topology("hgx-superpod").unwrap();

    let json = JsonCodec.encode(&spec, SCHEMA_V1).unwrap();
    assert_eq!(JsonCodec.decode::<GeneratorSpec>(&json).unwrap().0, spec);
    assert_eq!(
        AnyCodec::new(Format::Postcard)
            .decode::<GeneratorSpec>(&json)
            .unwrap()
            .0,
        spec
    );
    TxnRequest::put_if_missing(&key, json)
        .validate(&StoreLimits::default())
        .unwrap();

    let postcard = PostcardCodec.encode(&spec, SCHEMA_V1).unwrap();
    match PostcardCodec.decode::<GeneratorSpec>(&postcard) {
        Err(StoreError::Codec(text)) => {
            assert!(text.starts_with("invalid postcard payload"), "{text}");
        }
        other => panic!("postcard read back a tagged enum: {other:?}"),
    }
}

/// The transaction that commits an allocation: its GPUs are claimed if
/// none of them is, and the allocation is written with them.
#[test]
fn committing_an_allocation_is_one_valid_transaction() {
    let codec = AnyCodec::default();
    let allocation = allocation(64);
    let claim = codec.encode(allocation.id(), SCHEMA_V1).unwrap();
    let gpus = allocation.gpus();

    let claims: Vec<Key> = gpus.iter().map(|&gpu| Key::gpu_claim(gpu)).collect();
    let txn = TxnRequest::when(claims.iter().map(Compare::missing))
        .then(claims.iter().map(|key| Op::put(key, claim.clone())))
        .then([Op::put(
            Key::allocation(allocation.id()),
            codec.encode(&allocation, SCHEMA_V1).unwrap(),
        )])
        .otherwise(claims.iter().map(Op::get));

    assert_eq!(txn.op_count(), 64 + 65 + 64);
    assert!(!txn.is_read_only());
    txn.validate(&StoreLimits::default()).unwrap();

    // One claim key per GPU, in GPU order, all within the claims' range.
    let keys: Vec<Vec<u8>> = claims.iter().map(Key::to_bytes).collect();
    assert_eq!(keys.iter().collect::<BTreeSet<_>>().len(), 64);
    assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
    let (start, end) = (
        prefix(KeyKind::GpuClaim),
        prefix_end(&prefix(KeyKind::GpuClaim)),
    );
    assert!(keys.iter().all(|key| *key >= start && *key < end));
    // A claim key leads back to its GPU.
    for (key, gpu) in keys.iter().zip(&gpus) {
        assert_eq!(Key::parse(key).unwrap().gpu().unwrap(), *gpu);
    }

    // Claiming a GPU twice in one transaction is refused: the mistake
    // the claims exist to catch cannot be made inside one commit.
    let twice = TxnRequest::when([]).then([
        Op::put(&claims[0], claim.clone()),
        Op::put(&claims[0], claim),
    ]);
    assert!(matches!(
        twice.validate(&StoreLimits::default()),
        Err(StoreError::InvalidArgument(text)) if text.contains("writes a key twice")
    ));
}

/// Releasing: the allocation and its claims go in one transaction,
/// guarded by the revision the allocation was read at.
#[test]
fn releasing_an_allocation_is_one_valid_transaction() {
    let allocation = allocation(8);
    let key = Key::allocation(allocation.id());
    let txn = TxnRequest::when([Compare::unchanged_since(&key, Revision::new(12))])
        .then([Op::delete(&key).with_prev_kv()])
        .then(
            allocation
                .gpus()
                .into_iter()
                .map(|gpu| Op::delete(Key::gpu_claim(gpu))),
        )
        .otherwise([Op::get(&key)]);
    txn.validate(&StoreLimits::default()).unwrap();
    assert_eq!(txn.op_count(), 1 + 9 + 1);

    // The whole transaction is itself a value both formats carry.
    for codec in [AnyCodec::new(Format::Json), AnyCodec::new(Format::Postcard)] {
        let bytes = codec.encode(&txn, SCHEMA_V1).unwrap();
        assert_eq!(codec.decode::<TxnRequest>(&bytes).unwrap().0, txn);
    }
}

/// A key seen in a watch says what it is about without its value.
#[test]
fn a_key_leads_back_to_the_object_it_names() {
    let keys = [
        Key::workload(workload().id()),
        Key::allocation(allocation(8).id()),
        Key::reservation(reservation().id()),
        Key::health(&health().component()),
        Key::queue(queue().id()),
        Key::tenant(&tenant().id),
        Key::priority_class(&class().name),
        Key::policy("default", 1).unwrap(),
        Key::gpu_claim(GpuId::new(255)),
    ];
    for key in &keys {
        let seen = Key::parse(&key.to_bytes()).unwrap();
        assert_eq!(&seen, key);
        match seen.kind() {
            KeyKind::Workload => assert_eq!(&seen.workload_id().unwrap(), workload().id()),
            KeyKind::Allocation => {
                assert_eq!(&seen.allocation_id().unwrap(), allocation(8).id());
            }
            KeyKind::Reservation => {
                assert_eq!(&seen.reservation_id().unwrap(), reservation().id());
            }
            KeyKind::Health => assert_eq!(seen.component().unwrap(), health().component()),
            KeyKind::Queue => assert_eq!(&seen.queue_id().unwrap(), queue().id()),
            KeyKind::Tenant => assert_eq!(seen.tenant_id().unwrap(), tenant().id),
            KeyKind::PriorityClass => {
                assert_eq!(seen.priority_class_name().unwrap(), class().name);
            }
            KeyKind::Policy => assert_eq!(seen.policy_version().unwrap(), ("default", 1)),
            KeyKind::GpuClaim => assert_eq!(seen.gpu().unwrap(), GpuId::new(255)),
            other => panic!("{other} has no typed reader"),
        }
    }
    // Sorted, the keys group by kind.
    let mut sorted = keys.to_vec();
    sorted.sort();
    let bytes: Vec<Vec<u8>> = sorted.iter().map(Key::to_bytes).collect();
    assert!(bytes.windows(2).all(|pair| pair[0] < pair[1]));
}
