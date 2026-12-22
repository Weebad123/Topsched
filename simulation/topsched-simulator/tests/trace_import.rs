//! Trace import: every record of every fixture becomes exactly the
//! workload it describes, or is left out for the reason it should be.
//!
//! The fixtures, in `tests/fixtures/traces`:
//!
//! * `native.jsonl` — the native format: gangs and services, shapes
//!   given and left open, queues and classes, records out of order and
//!   at one moment, a blank line, and records with no GPUs, no runtime
//!   and too many GPUs.
//! * `jobs.csv` — a header and columns by name, times in seconds with
//!   decimals, a start and an end for the runtime, quoted fields with
//!   delimiters, doubled quotes and a line break in them, a job that
//!   never finished and one that asks for no GPUs.
//! * `positional.csv` — no header, columns by number, semicolons, GPUs
//!   in hundredths, CRLF line ends.
//!
//! For each, the test says what every record must come to — when it
//! arrives, its ID, kind, GPUs, runtime, queue, class and shape — and
//! holds what was imported to it, field by field.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use topsched_simulator::scenario::TimedWorkload;
use topsched_simulator::topsched_core::admission::PendingEntry;
use topsched_simulator::topsched_core::model::constraints::{GpuSelector, SparePolicy};
use topsched_simulator::topsched_core::model::gpu::GpuModel;
use topsched_simulator::topsched_core::model::ids::Timestamp;
use topsched_simulator::topsched_core::model::shape::ParallelismShape;
use topsched_simulator::topsched_core::model::workload::WorkloadKind;
use topsched_simulator::topsched_runtime::testing::ClusterPreset;
use topsched_simulator::workload::traces::{
    import, import_file, Column, CsvMapping, Dropped, ImportOptions, ImportStats, Imported,
    TimeUnit, TraceFormat, TraceRecord,
};
use topsched_simulator::SimError;
use topsched_testkit::gen::{comm_profile_for, shape_for};
use topsched_testkit::strategies::TenancyCtx;
use topsched_testkit::{Rng, Seed};

/// The GPUs of an NVLink domain of the cluster the traces are imported
/// for: a node of an HGX unit.
const DOMAIN: u32 = 8;

const SEED: Seed = Seed::new(0x7ace);

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/traces")
        .join(name)
}

/// The standard tenancy on an HGX unit: workloads of up to 64 GPUs.
fn ctx() -> TenancyCtx {
    TenancyCtx::standard(ClusterPreset::HgxSu)
}

/// The groups of a workload: given by the record, or drawn.
#[derive(Clone, Copy, Debug)]
enum Groups {
    /// So many groups of so many GPUs.
    Given(u32, u32),
    /// A gang whose shape the import draws.
    Drawn,
}

/// What a record must come to.
#[derive(Clone, Copy, Debug)]
struct Expected {
    line: u64,
    at_ms: u64,
    kind: WorkloadKind,
    gpus: u32,
    runtime_ms: u64,
    queue: &'static str,
    class: &'static str,
    groups: Groups,
}

/// Holds what was imported to what was expected, record by record.
fn assert_matches(imported: &Imported, expected: &[Expected], options: &ImportOptions) {
    let ctx = ctx();
    let (priorities, queues) = ctx.registries();
    // The shapes that were drawn are drawn again, in the same order.
    let mut rng = Rng::new(SEED);
    assert_eq!(
        imported.workloads.len(),
        expected.len(),
        "{:?}",
        imported.stats
    );
    for (TimedWorkload { at_ms, workload }, expect) in imported.workloads.iter().zip(expected) {
        let line = expect.line;
        assert_eq!(workload.id().as_str(), format!("t-{line}"));
        assert_eq!(*at_ms, expect.at_ms, "line {line}: when it arrives");
        assert_eq!(
            workload.submitted_at(),
            Timestamp::from_millis(options.origin.as_millis() + expect.at_ms),
            "line {line}"
        );
        assert_eq!(workload.kind(), expect.kind, "line {line}");
        assert_eq!(workload.total_gpus(), expect.gpus, "line {line}");
        let lifecycle = workload.lifecycle();
        assert_eq!(
            lifecycle
                .expected_runtime()
                .map(|runtime| runtime.as_millis()),
            Some(expect.runtime_ms),
            "line {line}: the runtime is the trace's"
        );
        assert!(lifecycle.preemptible());
        assert_eq!(workload.queue().as_str(), expect.queue, "line {line}");
        assert_eq!(
            workload.priority_class().as_str(),
            expect.class,
            "line {line}"
        );
        let queue = ctx
            .queues()
            .iter()
            .find(|queue| queue.id() == workload.queue())
            .unwrap();
        assert_eq!(
            (workload.tenant(), workload.project()),
            (queue.tenant(), queue.project())
        );
        assert_eq!(
            workload.constraints().gpu(),
            &GpuSelector::Model(GpuModel::H100Sxm),
            "line {line}"
        );
        assert_eq!(workload.spares(), SparePolicy::NONE);

        // One role set, of the groups asked for.
        let [role] = workload.role_sets() else {
            panic!("line {line}: one role set");
        };
        let service = expect.kind == WorkloadKind::Inference;
        assert_eq!(role.name(), if service { "server" } else { "worker" });
        let shape = match (expect.groups, service) {
            (Groups::Given(replicas, tp), true) => {
                assert_eq!((role.replicas(), role.gpus_per_replica()), (replicas, tp));
                assert_eq!(
                    (lifecycle.min_replicas(), lifecycle.max_replicas()),
                    (Some(1), Some(2 * replicas)),
                    "line {line}"
                );
                ParallelismShape::new(tp, 1, 1, 1, 1).unwrap()
            }
            (Groups::Given(workers, tp), false) => {
                assert_eq!((role.replicas(), role.gpus_per_replica()), (workers, tp));
                ParallelismShape::new(tp, 1, workers, 1, 1).unwrap()
            }
            (Groups::Drawn, _) => {
                let shape = shape_for(expect.gpus, DOMAIN, &mut rng);
                assert_eq!(role.gpus_per_replica(), shape.tp(), "line {line}");
                assert_eq!(role.replicas(), expect.gpus / shape.tp(), "line {line}");
                shape
            }
        };
        assert_eq!(role.shape(), Some(&shape), "line {line}");
        assert_eq!(role.comm(), Some(&comm_profile_for(&shape)), "line {line}");
        assert!(shape.tp() <= DOMAIN);

        // And admission takes it.
        PendingEntry::from_workload(workload, &priorities, &queues, ctx.models())
            .unwrap_or_else(|error| panic!("line {line}: {error}"));
    }
    // In the order they arrive.
    assert!(imported
        .workloads
        .windows(2)
        .all(|pair| pair[0].at_ms <= pair[1].at_ms));
    assert_eq!(imported.stats.kept, expected.len() as u64);
    assert_eq!(
        imported.stats.read,
        imported.stats.kept + imported.stats.dropped.total()
    );
}

use WorkloadKind::{Batch, Inference, Interactive, Training};

/// What `native.jsonl` must come to, in the order of arrival.
const NATIVE: [Expected; 7] = [
    Expected {
        line: 7,
        at_ms: 0,
        kind: Batch,
        gpus: 6,
        runtime_ms: 60_000,
        queue: "research-prod",
        class: "low",
        groups: Groups::Given(3, 2),
    },
    Expected {
        line: 1,
        at_ms: 2_000,
        kind: Training,
        gpus: 16,
        runtime_ms: 7_200_000,
        queue: "research-batch",
        class: "normal",
        groups: Groups::Drawn,
    },
    Expected {
        line: 2,
        at_ms: 6_000,
        kind: Inference,
        gpus: 8,
        runtime_ms: 86_400_000,
        queue: "platform",
        class: "high",
        groups: Groups::Given(2, 4),
    },
    Expected {
        line: 8,
        at_ms: 6_000,
        kind: Inference,
        gpus: 12,
        runtime_ms: 3_600_000,
        queue: "research-batch",
        class: "normal",
        groups: Groups::Given(3, 4),
    },
    Expected {
        line: 9,
        at_ms: 9_000,
        kind: Training,
        gpus: 64,
        runtime_ms: 1_800_000,
        queue: "research-batch",
        class: "normal",
        groups: Groups::Given(8, 8),
    },
    Expected {
        line: 10,
        at_ms: 9_500,
        kind: Interactive,
        gpus: 1,
        runtime_ms: 900_000,
        queue: "research-batch",
        class: "normal",
        groups: Groups::Drawn,
    },
    Expected {
        line: 11,
        at_ms: 17_000,
        kind: Training,
        gpus: 3,
        runtime_ms: 45_000,
        queue: "research-batch",
        class: "normal",
        groups: Groups::Given(3, 1),
    },
];

fn import_fixture(name: &str, format: &TraceFormat, options: &ImportOptions) -> Imported {
    import_file(
        fixture(name),
        format,
        options,
        &ctx(),
        DOMAIN,
        &mut Rng::new(SEED),
    )
    .unwrap_or_else(|error| panic!("{name}: {error}"))
}

#[test]
fn every_record_of_the_native_fixture_is_imported_exactly() {
    let options = ImportOptions::default();
    let imported = import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &options);
    assert_matches(&imported, &NATIVE, &options);
    assert_eq!(
        imported.stats,
        ImportStats {
            read: 10,
            dropped: Dropped {
                zero_gpus: 1,
                zero_runtime: 1,
                below_min_gpus: 0,
                too_large: 1,
                beyond_limit: 0,
            },
            kept: 7,
        }
    );
    println!(
        "traces: native.jsonl: {} records read, {} kept and matched field by field, {:?}",
        imported.stats.read, imported.stats.kept, imported.stats.dropped
    );
    // The same again, the same workloads; the shapes left open are
    // drawn from the generator given.
    assert_eq!(
        import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &options),
        imported
    );
}

#[test]
fn the_time_scale_and_the_limit_are_applied() {
    // Twice as fast: every arrival at half its time; the runtimes as
    // they were.
    let fast = ImportOptions {
        time_scale_bp: 20_000,
        origin: Timestamp::from_millis(5),
        ..ImportOptions::default()
    };
    let imported = import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &fast);
    let halved = NATIVE.map(|expect| Expected {
        at_ms: expect.at_ms / 2,
        ..expect
    });
    assert_matches(&imported, &halved, &fast);

    // A third as fast, rounded down to the millisecond.
    let slow = ImportOptions {
        time_scale_bp: 3_333,
        ..ImportOptions::default()
    };
    let imported = import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &slow);
    let stretched = NATIVE.map(|expect| Expected {
        at_ms: expect.at_ms * 10_000 / 3_333,
        ..expect
    });
    assert_matches(&imported, &stretched, &slow);
    assert_eq!(imported.workloads[1].at_ms, 6_000);

    // The first three that were handed in; the rest are counted.
    let limited = ImportOptions {
        limit: Some(3),
        ..ImportOptions::default()
    };
    let imported = import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &limited);
    assert_matches(&imported, &NATIVE[..3], &limited);
    assert_eq!(
        (imported.stats.kept, imported.stats.dropped.beyond_limit),
        (3, 4)
    );
    assert_eq!(imported.stats.read, 10);
    // A limit of more than there is, and of nothing.
    let all = ImportOptions {
        limit: Some(100),
        ..ImportOptions::default()
    };
    assert_eq!(
        import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &all)
            .stats
            .kept,
        7
    );
    let none = ImportOptions {
        limit: Some(0),
        ..ImportOptions::default()
    };
    let imported = import_fixture("native.jsonl", &TraceFormat::NativeJsonl, &none);
    assert!(imported.workloads.is_empty());
    assert_eq!(imported.stats.dropped.beyond_limit, 7);
}

/// The mapping of `jobs.csv`: columns by name, seconds, a start and an
/// end.
fn jobs_mapping() -> CsvMapping {
    CsvMapping {
        has_header: true,
        delimiter: ',',
        submit_col: "submitted".into(),
        submit_unit: TimeUnit::S,
        gpus_col: "gpus".into(),
        gpus_divisor: 1,
        runtime_col: None,
        start_col: Some("started".into()),
        end_col: Some("finished".into()),
        runtime_unit: TimeUnit::S,
        kind_col: Some("type".into()),
        queue_col: Some("vc".into()),
        default_queue: None,
        default_priority: Some("low".to_owned()),
        min_gpus: 2,
    }
}

#[test]
fn every_record_of_the_csv_fixture_is_imported_exactly() {
    let expected = [
        Expected {
            line: 2,
            at_ms: 0,
            kind: Training,
            gpus: 8,
            runtime_ms: 3_600_000,
            queue: "research-batch",
            class: "low",
            groups: Groups::Drawn,
        },
        // Submitted at 100.5 s; ran from 120.25 s to 720.75 s.
        Expected {
            line: 3,
            at_ms: 500,
            kind: Inference,
            gpus: 4,
            runtime_ms: 600_500,
            queue: "platform",
            class: "low",
            groups: Groups::Given(1, 4),
        },
        // Its note runs over two lines: the record begins on line 4.
        Expected {
            line: 4,
            at_ms: 30_000,
            kind: Training,
            gpus: 2,
            runtime_ms: 60_000,
            queue: "research-batch",
            class: "low",
            groups: Groups::Drawn,
        },
        Expected {
            line: 10,
            at_ms: 110_999,
            kind: Interactive,
            gpus: 2,
            runtime_ms: 600_500,
            queue: "research-prod",
            class: "low",
            groups: Groups::Drawn,
        },
    ];
    let options = ImportOptions::default();
    let format = TraceFormat::Csv(jobs_mapping());
    let imported = import_fixture("jobs.csv", &format, &options);
    assert_matches(&imported, &expected, &options);
    assert_eq!(
        imported.stats,
        ImportStats {
            read: 8,
            dropped: Dropped {
                // j-5 asks for none.
                zero_gpus: 1,
                // j-4 never finished; j-7 ended as it started.
                zero_runtime: 2,
                // j-6 asks for one, and two is the least.
                below_min_gpus: 1,
                too_large: 0,
                beyond_limit: 0,
            },
            kept: 4,
        }
    );
    println!(
        "traces: jobs.csv: {} records read, {} kept and matched field by field, {:?}",
        imported.stats.read, imported.stats.kept, imported.stats.dropped
    );

    // The same file with its columns by number.
    let by_number = CsvMapping {
        submit_col: 2.into(),
        gpus_col: 3.into(),
        start_col: Some(4.into()),
        end_col: Some(5.into()),
        kind_col: Some(6.into()),
        queue_col: Some(7.into()),
        ..jobs_mapping()
    };
    assert_eq!(
        import_fixture("jobs.csv", &TraceFormat::Csv(by_number), &options),
        imported
    );

    // With one GPU enough, j-6 is kept: a batch job, in the default
    // queue.
    let least_one = CsvMapping {
        min_gpus: 1,
        default_queue: Some("platform".to_owned()),
        ..jobs_mapping()
    };
    let imported = import_fixture("jobs.csv", &TraceFormat::Csv(least_one), &options);
    assert_eq!(imported.stats.kept, 5);
    let six = imported
        .workloads
        .iter()
        .find(|timed| timed.workload.id().as_str() == "t-8")
        .unwrap();
    assert_eq!((six.at_ms, six.workload.kind()), (60_000, Batch));
    assert_eq!(six.workload.queue().as_str(), "platform");
    assert_eq!(
        six.workload
            .lifecycle()
            .expected_runtime()
            .unwrap()
            .as_millis(),
        300_000
    );
    // j-3 names no queue either; j-1 names its own.
    let queue_of = |id: &str| {
        let timed = imported
            .workloads
            .iter()
            .find(|timed| timed.workload.id().as_str() == id);
        timed.unwrap().workload.queue().as_str().to_owned()
    };
    assert_eq!(
        (queue_of("t-4"), queue_of("t-2")),
        ("platform".to_owned(), "research-batch".to_owned())
    );
}

#[test]
fn every_record_of_the_positional_fixture_is_imported_exactly() {
    let mapping = CsvMapping {
        has_header: false,
        delimiter: ';',
        gpus_divisor: 100,
        queue_col: Some(Column::Index(4)),
        default_queue: Some("research-prod".to_owned()),
        ..CsvMapping::new(1, 2, 3)
    };
    let expected = [
        // Half a GPU is one.
        Expected {
            line: 3,
            at_ms: 0,
            kind: Training,
            gpus: 1,
            runtime_ms: 30_000,
            queue: "platform",
            class: "normal",
            groups: Groups::Drawn,
        },
        Expected {
            line: 1,
            at_ms: 500,
            kind: Training,
            gpus: 1,
            runtime_ms: 60_000,
            queue: "platform",
            class: "normal",
            groups: Groups::Drawn,
        },
        // Two and a half are three.
        Expected {
            line: 2,
            at_ms: 1_000,
            kind: Training,
            gpus: 3,
            runtime_ms: 120_000,
            queue: "research-prod",
            class: "normal",
            groups: Groups::Drawn,
        },
        Expected {
            line: 5,
            at_ms: 2_000,
            kind: Training,
            gpus: 8,
            runtime_ms: 5_000,
            queue: "platform",
            class: "normal",
            groups: Groups::Drawn,
        },
    ];
    let options = ImportOptions::default();
    let imported = import_fixture("positional.csv", &TraceFormat::Csv(mapping), &options);
    assert_matches(&imported, &expected, &options);
    assert_eq!(imported.stats.read, 5);
    assert_eq!(
        imported.stats.dropped,
        Dropped {
            zero_gpus: 1,
            ..Dropped::default()
        }
    );
    println!(
        "traces: positional.csv: {} records read, {} kept and matched field by field, {:?}",
        imported.stats.read, imported.stats.kept, imported.stats.dropped
    );
}

/// A trace written both ways is imported the same both ways.
#[test]
fn a_trace_in_json_lines_and_in_csv_is_the_same_trace() {
    const RECORDS: usize = 5_000;
    let mut rng = Rng::new(Seed::new(99));
    let queues = ["research-batch", "research-prod", "platform"];
    let kinds = [Training, Training, Training, Inference, Batch, Interactive];
    let records: Vec<TraceRecord> = (0..RECORDS)
        .map(|_| TraceRecord {
            submit_ms: 1_000_000 + rng.below(86_400_000),
            kind: *rng.pick(&kinds).unwrap(),
            // Some of none, and some too large.
            gpus: match rng.below(20) {
                0 => 0,
                1 => 65 + rng.below(100) as u32,
                _ => 1 + rng.below(64) as u32,
            },
            runtime_ms: if rng.bernoulli_bp(500) {
                0
            } else {
                1 + rng.below(36_000_000)
            },
            queue: rng
                .bernoulli_bp(6_000)
                .then(|| (*rng.pick(&queues).unwrap()).to_owned()),
            priority: None,
            tp: None,
            replicas: None,
            id: None,
        })
        .collect();
    let jsonl: String = records
        .iter()
        .map(|record| serde_json::to_string(record).unwrap() + "\n")
        .collect();
    // The same in CSV, with every field quoted that could be.
    let mut csv = String::from("submit,\"gpus\",runtime,kind,queue\n");
    for record in &records {
        let kind = serde_json::to_string(&record.kind).unwrap();
        csv.push_str(&format!(
            "{},\"{}\",{},{},{}\r\n",
            record.submit_ms,
            record.gpus,
            record.runtime_ms,
            kind,
            record.queue.as_deref().unwrap_or("")
        ));
    }
    let mapping = CsvMapping {
        kind_col: Some("kind".into()),
        queue_col: Some("queue".into()),
        min_gpus: 0,
        ..CsvMapping::new("submit", "gpus", "runtime")
    };
    let options = ImportOptions {
        time_scale_bp: 15_000,
        limit: Some(4_000),
        ..ImportOptions::default()
    };
    let ctx = ctx();
    let run = |text: &str, format: &TraceFormat| {
        import(
            Cursor::new(text.to_owned()),
            format,
            &options,
            &ctx,
            DOMAIN,
            &mut Rng::new(SEED),
        )
        .unwrap()
    };
    let native = run(&jsonl, &TraceFormat::NativeJsonl);
    let mapped = run(&csv, &TraceFormat::Csv(mapping));
    assert_eq!(native.stats, mapped.stats);
    assert_eq!(native.stats.read, RECORDS as u64);
    assert_eq!(native.stats.kept, 4_000);
    let dropped = native.stats.dropped;
    assert!(dropped.zero_gpus > 100 && dropped.zero_runtime > 100 && dropped.too_large > 100);
    assert!(dropped.beyond_limit > 0);

    // What every kept record came to, by its line: the record itself.
    let by_line: BTreeMap<u64, &TraceRecord> = (1..).zip(&records).collect();
    let first = native.workloads[0].workload.id().as_str()[2..]
        .parse::<u64>()
        .unwrap();
    let rebase = by_line[&first].submit_ms;
    for (a, b) in native.workloads.iter().zip(&mapped.workloads) {
        // The CSV has a header: its lines are one further down.
        let line: u64 = a.workload.id().as_str()[2..].parse().unwrap();
        assert_eq!(b.workload.id().as_str(), format!("t-{}", line + 1));
        assert_eq!(a.at_ms, b.at_ms);
        let (x, y) = (&a.workload, &b.workload);
        assert_eq!(x.role_sets(), y.role_sets(), "line {line}");
        assert_eq!(
            (x.kind(), x.queue(), x.lifecycle()),
            (y.kind(), y.queue(), y.lifecycle())
        );
        assert_eq!(x.submitted_at(), y.submitted_at());
        let record = by_line[&line];
        assert_eq!(
            a.at_ms,
            (record.submit_ms - rebase) * 10_000 / 15_000,
            "line {line}"
        );
        assert_eq!((x.kind(), x.total_gpus()), (record.kind, record.gpus));
        assert_eq!(
            x.lifecycle().expected_runtime().unwrap().as_millis(),
            record.runtime_ms
        );
        assert_eq!(
            x.queue().as_str(),
            record.queue.as_deref().unwrap_or("research-batch")
        );
    }
    println!(
        "traces: {RECORDS} generated records, as JSON Lines and as CSV: {} kept either way, \
         each matching its record; {dropped:?}",
        native.stats.kept
    );
}

// ---------------------------------------------------------------------
// What cannot be read
// ---------------------------------------------------------------------

/// The line and the message an import of `text` is refused with.
fn refusal(text: &str, format: &TraceFormat) -> (u64, String) {
    let imported = import(
        Cursor::new(text.to_owned()),
        format,
        &ImportOptions::default(),
        &ctx(),
        DOMAIN,
        &mut Rng::new(SEED),
    );
    match imported {
        Err(SimError::Trace { line, message }) => (line, message),
        other => panic!("{text:?}: {other:?}"),
    }
}

#[test]
fn a_record_that_cannot_be_read_is_an_error_with_its_line() {
    let good = r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime_ms": 1000}"#;
    let native = TraceFormat::NativeJsonl;
    let cases: [(&str, u64, &str); 12] = [
        (
            "{\"submit_ms\": 0, \"kind\": \"training\", \"gpus\": 8",
            3,
            "EOF",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": "eight", "runtime_ms": 1}"#,
            3,
            "gpus: invalid type",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime": 1}"#,
            3,
            "unknown field `runtime`",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8}"#,
            3,
            "missing field `runtime_ms`",
        ),
        (
            r#"{"submit_ms": 0, "kind": "mining", "gpus": 8, "runtime_ms": 1}"#,
            3,
            "kind: unknown variant `mining`",
        ),
        (
            r#"{"submit_ms": -5, "kind": "training", "gpus": 8, "runtime_ms": 1}"#,
            3,
            "submit_ms: invalid value",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime_ms": 1, "queue": "nowhere"}"#,
            3,
            "there is no queue \"nowhere\"",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime_ms": 1, "priority": "urgent"}"#,
            3,
            "there is no priority class \"urgent\"",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime_ms": 1, "tp": 3}"#,
            3,
            "8 GPU(s) are not groups of 3 GPU(s) each",
        ),
        (
            r#"{"submit_ms": 0, "kind": "inference", "gpus": 8, "runtime_ms": 1, "tp": 4, "replicas": 3}"#,
            3,
            "8 GPU(s) are not 3 group(s) of 4 GPU(s) each",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 32, "runtime_ms": 1, "tp": 16}"#,
            3,
            "a group of 16 GPUs fits no NVLink domain",
        ),
        (
            r#"{"submit_ms": 0, "kind": "training", "gpus": 8, "runtime_ms": 1, "replicas": 0}"#,
            3,
            "8 GPU(s) are not 0 group(s)",
        ),
    ];
    for (bad, line, says) in cases {
        // A good record, a blank line, the bad one, and a good one.
        let text = format!("{good}\n\n{bad}\n{good}\n");
        let (at, message) = refusal(&text, &native);
        println!("traces: refused at line {at}: {message}");
        assert_eq!(at, line, "{bad}: {message}");
        assert!(message.contains(says), "{bad}: {message}");
    }

    let mapping = TraceFormat::Csv(CsvMapping {
        start_col: Some("start".into()),
        end_col: Some("end".into()),
        runtime_col: None,
        kind_col: Some("kind".into()),
        ..CsvMapping::new("submit", "gpus", "unused")
    });
    let header = "submit,gpus,start,end,kind";
    let cases: [(&str, u64, &str); 9] = [
        (
            "1,2,3",
            3,
            "the end is in column 3, and the line has 3 field(s)",
        ),
        (
            "soon,2,3,4,training",
            3,
            "the submit time: \"soon\" is not a number",
        ),
        (",2,3,4,training", 3, "the submit time is empty"),
        ("1,-2,3,4,training", 3, "the GPUs: \"-2\" is not a number"),
        (
            "1,2,9,4,training",
            3,
            "it ends at 4 ms, before it starts at 9 ms",
        ),
        ("1,2,3,4,mining", 3, "\"mining\" is no kind of workload"),
        ("1,2,3,4,\"training", 3, "a quoted field is never closed"),
        (
            "1,2,3,4,\"training\"x",
            3,
            "field 4: something follows the quote that closes it",
        ),
        ("1,2,3,1e9,training", 3, "the end: \"1e9\" is not a number"),
    ];
    for (bad, line, says) in cases {
        let text = format!("{header}\n1,2,3,4,training\n{bad}\n1,2,3,4,training\n");
        let (at, message) = refusal(&text, &mapping);
        println!("traces: refused at line {at}: {message}");
        assert_eq!(at, line, "{bad}: {message}");
        assert!(message.contains(says), "{bad}: {message}");
    }
    // A record that began lines ago is named by where it began.
    let text = format!("{header}\n1,2,3,4,training\n1,2,\"3\n\n4\",x,training\n");
    assert_eq!(refusal(&text, &mapping).0, 3);
    // A header without a column that is named.
    let (at, message) = refusal("submit,gpus,start,kind\n1,2,3,training\n", &mapping);
    assert_eq!(at, 1);
    assert!(
        message.contains("the header has no column \"end\""),
        "{message}"
    );
}

#[test]
fn a_mapping_or_an_option_that_is_none_is_refused_before_anything_is_read() {
    let ctx = ctx();
    let run = |format: &TraceFormat, options: &ImportOptions| {
        import(
            Cursor::new("not,a,trace\n"),
            format,
            options,
            &ctx,
            DOMAIN,
            &mut Rng::new(SEED),
        )
    };
    let no_runtime = TraceFormat::Csv(CsvMapping {
        runtime_col: None,
        ..CsvMapping::new(0, 1, 2)
    });
    assert!(matches!(
        run(&no_runtime, &ImportOptions::default()),
        Err(SimError::Scenario { path, .. }) if path == "csv.runtime_col"
    ));
    let stopped = ImportOptions {
        time_scale_bp: 0,
        ..ImportOptions::default()
    };
    assert!(matches!(
        run(&TraceFormat::NativeJsonl, &stopped),
        Err(SimError::Scenario { path, .. }) if path == "time_scale_bp"
    ));
    // A file that is not there.
    let missing = import_file(
        fixture("nowhere.jsonl"),
        &TraceFormat::NativeJsonl,
        &ImportOptions::default(),
        &ctx,
        DOMAIN,
        &mut Rng::new(SEED),
    );
    assert!(matches!(missing, Err(SimError::Io(_))));
    // An empty trace is an empty import.
    let empty = import(
        Cursor::new(""),
        &TraceFormat::NativeJsonl,
        &ImportOptions::default(),
        &ctx,
        DOMAIN,
        &mut Rng::new(SEED),
    )
    .unwrap();
    assert_eq!(
        (empty.workloads.len(), empty.stats),
        (0, ImportStats::default())
    );
}
