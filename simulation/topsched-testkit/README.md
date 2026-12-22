# topsched-testkit

The shared testing toolkit of topsched. Everything above the runtime
layer — the simulator, the benchmarks, the command-line tools — tests
with the tools in this crate: randomness that can be repeated,
generators, small clusters with known answers, invariants, golden
files, and a harness that runs a property over many seeds and makes
what fails small.

```toml
[dev-dependencies]
topsched-testkit = { path = "../../simulation/topsched-testkit" }
```

```rust
use topsched_testkit::prelude::*;
```

The Rust examples below are compiled and run with the crate's doc
tests.

## Modules

| Module | What it offers |
| --- | --- |
| [`seed`](#seed) | `Seed`, `Rng`, `ReproLine` |
| [`strategies`](#strategies) | proptest strategies for the core's types |
| [`gen`](#gen) | Generators that scale: clusters, occupancy, workloads, faults |
| [`fixtures`](#fixtures) | Five hand-built clusters with known facts, and `SnapshotFixture` |
| [`invariants`](#invariants) | What must always hold, for a state, a store and an event log |
| [`golden`](#golden) | Golden files, a readable placement map, the placement catalogue |
| [`harness`](#harness) | `PropertyRun` and delta debugging |
| `prelude` | The items most tests use, in one import |

### seed

Nothing in the crate reads a clock or the system's entropy. Every
random choice comes from a `Seed`; a label derives an independent
stream from it, so that changing one generator's draws leaves the
others as they were.

```rust
use topsched_testkit::{ReproLine, Rng, Seed};

let seed = Seed::from_env_or(&["TOPSCHED_SEED"], Seed::new(42));
let mut arrivals = Rng::new(seed.derive("arrivals"));
let gpus = arrivals.range_inclusive(1, 64);
assert!(
    (1..=64).contains(&gpus),
    "{}",
    ReproLine::new(seed, "arrivals", "my-crate")
);
```

### strategies

proptest strategies for the core's types: valid by construction, and
shrinking toward small values. `sample` draws from a strategy with a
seed, outside a proptest run.

```rust
use topsched_testkit::strategies::{parallelism_shape, sample};
use topsched_testkit::Seed;

for shape in sample(&parallelism_shape(64, 8), Seed::new(1), 20) {
    assert!(shape.world_size() <= 64 && shape.tp() <= 8);
}
```

### gen

Generators for scenarios too large for proptest: clusters of a family
and size, irregular fabrics, background occupancy, health noise,
workload streams, three adversarial workload sets, and fault plans at
measured rates. One root seed, a separate stream for each.

```rust
use topsched_testkit::prelude::*;
use topsched_testkit::topsched_core::topology::loader::from_spec;

let config = GenConfig::new(Seed::new(7));
let spec = random_spec(&mut config.topology_rng(), Family::Hgx, ScaleBounds::new(64, 512)).unwrap();
let cluster = from_spec(&spec).unwrap();
let day = 24 * 60 * 60 * 1_000;
let plan = generate_plan(&FaultModel::default(), &cluster, day, &mut config.faults_rng());
assert!(plan.is_sorted());
```

### fixtures

Five clusters small enough to draw on paper — two hosts on two rails,
one NVL72 rack, two zones behind oversubscribed uplinks, two planes, a
degraded uplink — each with the facts a test can hold the core to: GPU
counts, hop counts between named GPUs, the largest gang that fits.
`SnapshotFixture` puts a cluster into a known state.

```rust
use topsched_testkit::prelude::*;

let (cluster, facts) = two_node_two_rail();
assert_eq!(facts.hops("n0g0", "n1g0"), Some(Some(1)));
let snapshot = SnapshotFixture::new(cluster)
    .occupy(&[facts.gpu("n0g0")], "train")
    .build()
    .unwrap();
assert_eq!(snapshot.allocations().len(), 1);
```

### invariants

What must hold of a cluster's state (`StateSubject`), of the store
(`StoreSubject`) and of a run's event log (`TraceSubject`). An
`InvariantSet` checks a subject against many at once and returns every
`Violation`, sorted; `standard()` is the full set for a subject.
`assert_deterministic` and `assert_thread_independent` check that a
function gives the same canonical JSON every time.

```rust
use std::collections::BTreeMap;
use topsched_testkit::prelude::*;

let (cluster, facts) = dual_plane_small();
let snapshot = SnapshotFixture::new(cluster.clone())
    .occupy(&[facts.gpu("n0g0"), facts.gpu("n0g1")], "train")
    .build()
    .unwrap();
let workloads = BTreeMap::new();
let subject = StateSubject::new(&cluster, &snapshot, &workloads);
let violations = InvariantSet::<StateSubject<'_>>::standard().check(&subject);
assert!(violations.is_empty(), "{violations:?}");

assert_deterministic(3, || snapshot.allocations().len());
```

### golden

`Golden::new(dir, name)` is the file `{dir}/{name}.golden`.
`assert_eq_text` and `assert_eq_json` (canonical JSON, pretty-printed)
compare with it and, where they differ, fail with a line diff.
`render_placement` draws an allocation as a map, one line per NVLink
domain:

```text
z0/nvl1  n1[. 0 1 2]
z1/nvl3  n3[. 3 4 5]
ranks 6, spares 0 | hops max 3, 0 pair(s) not joined | leaf domains 2, oversubscribed crossings 2 | rails aligned 6/6 | planes 0 | reserved link/16 300000 Mbps, ...
```

`golden_scenarios()` is a catalogue of 16 placements on the fixtures —
compact training, a split across an oversubscribed boundary, rail
alignment, spares, a forbidden domain, plane pinning, a degraded link,
inference spread, fragmentation, exclusive nodes, a gang of two role
sets, and four that stay pending with their reasons — and
`run_placement_goldens(dir)` runs each through `Placer` or
`ReplicaPlacer` with the default policy and holds the result to its
file. This crate's own files are in `tests/golden/placement`.

```rust
use topsched_testkit::golden::Golden;

let dir = std::env::temp_dir().join("topsched-testkit-readme");
// Written on the first run, as UPDATE_GOLDEN=1 would have it ...
Golden::new(&dir, "squares").updating(true).assert_eq_json(&[1, 4, 9]);
// ... and compared from then on.
let golden = Golden::new(&dir, "squares").updating(false);
golden.assert_eq_json(&[1, 4, 9]);
let differs = golden.check_json(&[1, 4, 10]).unwrap_err().to_string();
assert!(differs.contains("-   9\n+   10\n"));
# std::fs::remove_dir_all(&dir).unwrap();
```

### harness

`PropertyRun` runs a property once per seed, on several threads, and
reports every seed it fails for. `minimise` is delta debugging (ddmin)
over a list; `minimise_scenario` applies it to a scenario's fault
events and then to its workloads.

```rust
use topsched_testkit::prelude::*;

PropertyRun::new("my-crate", "sums_are_even")
    .seeds(32)
    .run(|_seed, rng| {
        let n = rng.below(1_000);
        if (n + n) % 2 == 0 {
            Ok(())
        } else {
            Err(Failure::because(format!("{n} + {n} is odd")))
        }
    });

// A bug that needs events 3 and 7 both: exactly those are left.
let found = minimise((0..100).collect(), |part: &[u32]| part.contains(&3) && part.contains(&7), 1_000);
assert_eq!(found.items, [3, 7]);
assert!(found.is_minimal());
```

`minimise` returns a `Minimised`: the items, the number of runs, and a
status that says whether the result is 1-minimal (taking out any single
item makes it pass) or the run budget was reached first.

## Reproducing a failure

A failing `PropertyRun` prints, for every failing seed, the command
that runs that seed again, and the violations:

```text
no_double_booking: seed 0x000000000000002a failed
TOPSCHED_SEED=0x000000000000002a cargo test -p topsched-simulator no_double_booking -- --nocapture
1 invariant violation(s):
  [safety] no_double_occupancy: GPU 17 is held by allocation a-c3 and by allocation b-c4 (...)
written to target/topsched-failures/no_double_booking-0x000000000000002a.json
```

* **The line** is a `ReproLine`. Paste it into a shell: `TOPSCHED_SEED`
  makes the run that one seed alone, with the same generator, so the
  same failure comes back. If the test is `#[ignore]`d, add
  `--ignored` at the end.
* **`TOPSCHED_SEED`** forces one seed (decimal, or hexadecimal after
  `0x`). It wins over everything else.
* **`TOPSCHED_SEEDS`** is how many seeds a run takes, from where it
  starts, in place of the number the test gave: `TOPSCHED_SEEDS=10000`
  turns a test into a soak.
* **The failure file**,
  `target/topsched-failures/{test}-{seed}.json`, holds the seed, the
  line, the violations and the failure's artefact — whatever the
  property attached: the scenario, an event log. A property that calls
  `minimise_scenario` also leaves `{test}-{seed}.min.json` beside it,
  with the workloads and fault events that are still needed to fail.

Which seeds are run does not depend on the number of threads, and every
seed is run whatever fails: the run panics once, at the end, with all
failing seeds in the message. A property that panics has failed for
its seed.

For a test that does not use the harness, read the seed with
`Seed::from_env_or(&[SEED_ENV], default)` and print a `ReproLine` in
the failure message; the line then does the same.

## Updating golden files

A golden file is only ever written when asked:

```sh
UPDATE_GOLDEN=1 cargo test -p topsched-testkit --test golden_placement
git diff simulation/topsched-testkit/tests/golden
```

With `UPDATE_GOLDEN=1` a comparison writes the file and passes. Review
the diff of the golden files as you would the change that caused it,
and commit them together. A golden file that is missing fails the test
with these instructions and with what would be written. Lines are
compared; line endings and trailing empty lines are not.

When a scenario is added to or removed from the catalogue, its file is
added or removed with it: the test fails if the files and the
scenarios are not the same set.

## The independence rule

An invariant must not ask the code it checks whether the code is
right. Each one computes what it expects from the raw facts — the
topology, the allocations, the workload specs, the keys of the store,
the entries of the log — with loops simple enough to read, and never
calls the capacity index, the placement filters or the admission
ledger to decide what is correct. Those are called only to be
compared: `occupancy_matches_allocations` asks the index what it says
of every GPU and holds the answer to its own recount.

The same goes for `render_placement`: its summary line is worked out
from the topology and the allocation, not taken from the placer's
score, so a golden file does not move when the scoring does unless the
placement itself moves.

If you add an invariant, keep to the rule, give it one deliberate
corruption that only it catches (`tests/invariants_detection.rs`), and
run the false-positive sweeps (`tests/invariants_valid.rs`).

## Relation to `topsched-runtime`'s `testing` module

`topsched_runtime::testing` is the lower layer: cluster presets
(`ClusterPreset`), the standard tenancy (`TenancyPreset`), a
`BootstrapBundle` of both, and a seeded `WorkloadFactory`. It has no
view on what is correct. With `topsched_runtime::embedded` — the
`SteppedRuntime`, its `AutoAgent` and its `EventLog` — it is what a
test of the runtime layer itself needs.

This crate builds on it and does not repeat it. The strategies and
generators take the presets and the tenancy from there; the workload
generators make their workloads for a `BootstrapBundle`; a
`StateSubject` is made of a `SteppedRuntime`'s mirror, a `StoreSubject`
of its store, a `TraceSubject` of its `EventLog`. What this crate adds
is everything that judges or explores: the invariants, the
distributions and fault models, the fixtures with known answers, the
golden files and the harness. `topsched-runtime` does not depend on
this crate; this crate re-exports it as `topsched_testkit::topsched_runtime`
(and the core as `topsched_testkit::topsched_core`), so a test needs
one dependency.

## Running the tests

```sh
cargo test -p topsched-testkit
# The performance limits of the invariants hold in release mode:
cargo test --release -p topsched-testkit --test invariants_perf -- --nocapture
```

`tests/harness_repro.rs` runs the repro lines of a planted failure as
real `cargo test` commands, in an unoptimised build only.
