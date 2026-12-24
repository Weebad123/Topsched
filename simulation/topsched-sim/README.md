# topsched-sim

The simulation layer of topsched, behind one crate.

The simulation layer runs the real scheduler — the engine of the
runtime layer, its cycles and its store — on a virtual clock, against
clusters, workloads, faults and node agents that are generated or
replayed, and checks what it does against invariants as it goes. One
scenario and one seed give one run, event for event, on every machine
and on any number of threads. It is where a change of policy or of code
is tried before it reaches a cluster.

## The layer

| Crate | In `topsched-sim` as | What it is |
| --- | --- | --- |
| `topsched-testkit` | `topsched_sim::testkit` | Seeds and repeatable randomness, generators of clusters, workloads and faults, fixtures, invariants, golden files and a property harness. |
| `topsched-simulator` | `topsched_sim::simulator` | The discrete-event simulator: scenarios, the world around the scheduler, the runner, reports, replay and the comparison of policies. |
| `topsched-runtime` | `topsched_sim::runtime` | The layer below, whole: store, engine and API, and through it the scheduling core. |

The dependency runs one way, testkit → simulator. On top of the two
this crate adds what composes them:

| Module | Feature | Contents |
| --- | --- | --- |
| `catalog` | | The bundled scenarios, and those of a directory of your own, by name, with tags and costs, loaded with overrides. |
| `suites` | | Named sets of scenarios run together, seed by seed, in parallel: `smoke`, `regression`, `scale`, `adversarial`, and suites written in TOML. |
| `baseline` | | The regression gate: a suite's medians kept as a baseline, and a later run held to them within tolerances. |
| `sweep` | `studies` | One scenario run over a grid of its parameters. |
| `capacity` | `studies` | What-if capacity planning against a service level. |
| `prelude` | | What it takes to build, run, compare and study simulations, for one glob import. |

| Feature | Default | What it adds |
| --- | --- | --- |
| `studies` | on | The modules `sweep` and `capacity`, and their names in the prelude. |

## Depending on it

The crate is a member of the topsched workspace and is used from it by
path. It is not meant to be published as it is: the bundled scenarios
are embedded from the workspace's `scenarios/` directory.

```toml
[dependencies]
topsched-sim = { path = "simulation/topsched-sim" }
# Without the studies:
# topsched-sim = { path = "simulation/topsched-sim", default-features = false }
```

```rust
use topsched_sim::prelude::*;

let catalog = Catalog::builtin();
assert!(catalog.get("nvl72-mixed").is_some());
```

## Usage

The two examples are the quickest way in:

```text
cargo run --release --example quickstart -p topsched-sim
cargo run --release --example policy_shootout -p topsched-sim
```

`quickstart` runs one scenario with a progress line every ten simulated
minutes and writes its report to a temporary directory;
`policy_shootout` compares three policies on two scenarios and says,
metric by metric, what a sign test makes of the difference.

### Run one scenario

```rust,no_run
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(2 * 60 * 60 * 1_000),
        ..Overrides::default()
    };
    let scenario = catalog.load("nvl72-mixed", &overrides)?;

    let result = Runner::new(scenario.clone())?.run()?;
    assert!(result.violations.is_empty());

    let report = SimReport::from(&result, &scenario);
    println!("{}", report.to_markdown());
    // report.json, report.md, series.csv, events.jsonl and replay.json.
    report.write_all("target/nvl72-mixed")?;
    Ok(())
}
```

A scenario of your own is a YAML file, read with `Scenario::load`, or a
value built in code with `Scenario::new`.

### Run a suite

```rust,no_run
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    // Every scenario tagged `smoke`, for an hour each, on eight threads.
    let result = run_suite(&Suite::smoke(&catalog)?, &catalog, 8, None)?;
    println!("{}", result.to_markdown());
    assert_eq!(result.violations(), 0);

    // A suite of your own, in TOML.
    let nightly = Suite::from_toml_str(
        r#"
name = "nightly"

[[entries]]
scenario = "hgx-busy"
seeds = [1, 2, 3]
overrides = { horizon_ms = 21600000, policy_overrides = { backfill_enabled = false } }
"#,
    )?;
    let result = run_suite(&nightly, &catalog, 8, None)?;
    println!("{}", result.to_json());
    Ok(())
}
```

A suite's result has every run whole and, per scenario, every metric
across its seeds: the median, the least and the most, and the 10th and
90th percentiles. Its deterministic section is the same, byte for byte,
on any number of threads.

### Check the regression gate, and update a baseline

```rust,no_run
use topsched_sim::baseline::update_if_requested;
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let result = run_suite(&Suite::regression(&catalog), &catalog, 8, None)?;

    // With UPDATE_BASELINE=1 the baseline is written from this run.
    let path = "baselines/regression.json";
    if update_if_requested(path, &result, std::env::vars())? {
        println!("wrote {path}");
        return Ok(());
    }
    let report = Gate::default().check(&result, &Baseline::load(path)?);
    println!("{}", report.to_markdown());
    std::process::exit(if report.passed { 0 } else { 1 });
}
```

The workspace's own baseline, `baselines/regression.json`, is checked
by the crate's tests and written again, after a change that is meant to
move the metrics, with:

```text
UPDATE_BASELINE=1 cargo test --release -p topsched-sim --test gate
```

### Compare policies

```rust,no_run
use serde_json::json;
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(6 * 60 * 60 * 1_000),
        ..Overrides::default()
    };
    let base = catalog.load("nvl72-steady", &overrides)?;
    let report = Comparison::new(
        base,
        vec![
            ("default".into(), Variant::overrides(json!({}))?),
            (
                "no-backfill".into(),
                Variant::overrides(json!({ "backfill_enabled": false }))?,
            ),
            (
                "hops-off".into(),
                Variant::overrides(json!({ "weight_scale_bp": { "hops": 0 } }))?,
            ),
        ],
        (1..=10).map(Seed::new).collect(),
    )?
    .run()?;
    println!("{}", report.to_markdown());
    Ok(())
}
```

Every variant meets the same days: with one seed, the same workloads at
the same times and the same faults. The report has, per metric and
variant, the paired differences, their mean and median, wins, losses
and ties, and a sign test at the 5 % level.

### Run a sweep

```rust,no_run
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(6 * 60 * 60 * 1_000),
        ..Overrides::default()
    };
    let grid = Grid::new(
        catalog.load("nvl72-mixed", &overrides)?,
        vec![
            Axis::LoadScaleBp(vec![2_500, 5_000, 7_500, 10_000]),
            Axis::Policy(vec![
                ("default".into(), PolicySource::Default),
                (
                    "no-backfill".into(),
                    PolicySource::Toml("backfill_enabled = false".into()),
                ),
            ]),
        ],
        (1..=5).map(Seed::new).collect(),
    );
    let report = Sweep::run(&grid, 8)?;
    println!("{}", report.to_markdown());
    // Plain data for plotting: one line a policy.
    for curve in report.curves(XAxis::OfferedBp, "wait_p99_ms.normal")? {
        println!("{}: {:?}", curve.label, curve.points);
    }
    Ok(())
}
```

### A capacity study

```rust,no_run
use topsched_sim::prelude::*;

fn main() -> Result<(), SimError> {
    let catalog = Catalog::builtin();
    let overrides = Overrides {
        horizon_ms: Some(6 * 60 * 60 * 1_000),
        ..Overrides::default()
    };
    let base = catalog.load("nvl72-mixed", &overrides)?;
    // Workloads of the normal class wait ten minutes at the most.
    let slo = Slo::default().wait_p99_ms("normal", 10 * 60 * 1_000);
    let study = CapacityStudy::new(base, slo, (1..=5).map(Seed::new).collect())?;

    // The highest load, from a quarter of the scenario's to all of it.
    let report: CapacityReport = study.max_load(2_500, 10_000)?;
    println!("{}", report.to_markdown());
    // The smallest cluster, and the most faults.
    let smallest = study.min_cluster(vec![ClusterPreset::Nvl72Su, ClusterPreset::Nvl72Two])?;
    let headroom = study.failure_headroom(vec![10_000, 100_000, 1_000_000])?;
    println!("{}\n{}", smallest.answer(), headroom.answer());
    Ok(())
}
```

## Reproducing a failing run

Everything random in a run follows from its scenario's seed, each kind
of thing on a stream of its own, and nothing reads the wall clock.

1. **Take the seed.** A report prints the seed, the scenario's
   fingerprint and the command that runs it again; a property run of
   the testkit's harness prints one line per failing seed:

   ```text
   TOPSCHED_SEED=0x0000000000000025 cargo test -p topsched-sim fifty_seeds_of_the_starvation_trap_hold_and_a_repro_line_reruns_its_seed -- --nocapture
   ```

   `TOPSCHED_SEED` takes the place of the seed a scenario file says,
   and makes a property run that one seed alone.

2. **Run it again.** The same scenario with the same seed is the same
   run: the deterministic part of the report and the event log are the
   same, byte for byte. For a scenario file:

   ```text
   TOPSCHED_SEED=0x0000000000000025 cargo run --release -p topsched-simulator --example simulate -- scenarios/nvl72-mixed.yaml
   ```

3. **Replay it.** A run's `replay.json` — written by
   `SimReport::write_all`, or made with `ReplayFile::new` — holds the
   scenario with nothing left to look up, and the digests of the event
   log every thousand events. `Replayer::verify` runs it again and
   names the first event at which the two part;
   `Replayer::reproduce_violation` stops the run where a violation was
   found and hands over the world as it was then.

4. **Make it small.** The testkit's `minimise_scenario` cuts a failing
   scenario's faults and workloads down to those that still fail.

## The built-in scenarios

The scenarios bundled with the workspace, in `scenarios/`, as
`Catalog::builtin()` has them:

| Scenario | Tags | Cost | What it is |
| --- | --- | --- | --- |
| `failure-heavy` | faults, inference, training | large | Two NVL72 scalable units under ten times the published fault rate, with gangs that hold hot spares. |
| `fragmentation-trap` | smoke, regression, adversarial, training | small | A single-GPU job for every node of an HGX scalable unit, then a gang that needs half the nodes whole. |
| `hgx-busy` | regression, training | small | One HGX scalable unit under a training load it can just carry: large gangs wait for whole nodes among small jobs. |
| `hgx-training-only` | smoke, faults, training | medium | One HGX scalable unit under far more training gangs than it has room for. |
| `large-20k` | scale, faults, training | large | Eighty HGX scalable units, 20 480 GPUs, a day, ten thousand workloads. |
| `nvl72-mixed` | smoke, faults, inference, training | medium | Two NVL72 scalable units under a mixed load of about twice what they have. |
| `nvl72-steady` | regression, faults, inference, training | small | `nvl72-mixed` at a quarter of its rate: a load the cluster can carry. |
| `quota-storm` | smoke, regression, adversarial, training | small | Every queue asks for its whole limit at the same moment. |
| `starvation-trap` | regression, adversarial, training | medium | A gang of half the cluster, and a stream of small jobs of a higher class. |

| Suite | Scenarios | Seeds | Horizon |
| --- | --- | --- | --- |
| `smoke` | tagged `smoke` | each its own | one hour |
| `regression` | tagged `regression` | ten each, derived from a fixed root by the scenario's name | six hours |
| `scale` | `large-20k` | its own | as written: a day |
| `adversarial` | tagged `adversarial` | five each | six hours |

## Reading the gate's report

`GateReport::to_markdown` is written for a comment on a pull request.
Its first line is the verdict; under it, a table with one row for every
metric that was compared:

```text
## Regression gate: regression — ❌ failed

1 regressions, 0 improvements, 45 unchanged; 0 invariant violations.

| Entry | Metric | Baseline | Current | Change | Tolerance | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| hgx-busy | `fragmentation_bp_8` | 26.29 % | 31.52 % | +5.23 pp (+19.89 %) | 200 bp absolute | ❌ regression |
| hgx-busy | `utilisation_bp` | 75.85 % | 75.80 % | -0.05 pp (-0.06 %) | 100 bp absolute | unchanged |
```

* **Baseline** and **Current** are medians across the entry's seeds,
  each in its unit. **Change** is current less baseline, and in
  brackets relative to the baseline.
* **Tolerance** is what the metric's spec allows it to be *worse* by:
  absolute, in the metric's own units, or relative to the baseline. A
  metric exactly at its tolerance passes; one unit past it is a
  **regression**. Better than the baseline by more than the tolerance
  is an **improvement**, which passes and is a reason to update the
  baseline.
* **Any invariant violation fails the gate**, whatever the metrics say.
* **Stale baseline** means the run is not the experiment the baseline
  recorded — another scenario file, other seeds or overrides, another
  policy. It fails unless the gate is told `allow_stale(true)`; the
  metrics are compared all the same, but a difference between two
  experiments is not a regression of one.
* Metrics that one side has and the other has not — the waiting time
  of a class of which nothing ran — are listed under the table and do
  not fail the gate.

The default tolerances: utilisation and goodput 100 bp, fragmentation
200 bp, fairness 200 bp, inference availability 50 bp, all absolute;
wait p99 per class and lost GPU-hours 10 %, JCT p50 and mean slowdown
5 %, mean hops per placement 3 %, all relative.

## Running the tests

```text
cargo test -p topsched-sim
cargo test --release -p topsched-sim --test simulation_e2e -- --nocapture
cargo test --release -p topsched-sim --test regression_gate -- --nocapture
cargo test --release -p topsched-sim --test determinism -- --nocapture
cargo bench -p topsched-sim --bench studies
```

The integration tests run suites of many seeds for hours of simulated
time. They are sized for an optimised build; an unoptimised one runs
the same tests smaller where it can, and the regression suite at full
size, which takes it about half an hour.

## Limitations

* **Job speed is relative.** A job's speed on a placement is the
  performance model's estimate of that placement against its estimate
  of the ideal one. It ranks placements; it does not predict seconds
  per step of a real workload.
* **The simulator is a perfect failure detector.** A fault is known to
  the scheduler in the millisecond it happens, and a job on failed
  hardware is failed at once. Detection delays, false alarms and
  partial failures are not modelled.
* **One engine.** A simulation runs a single scheduler engine: an
  engine crash is followed by a restart on the same store, after the
  lease has run out. Leader failover between several engines is not
  simulated, and a `LeaderPause` fault is recorded as unsupported.
* **Capacity studies assume more load never helps.** `max_load`
  bisects, which is only right if every load above a failing one
  fails. Every evaluated point is recorded, two further points are
  probed, and a report says `non_monotone` and lists the points when a
  higher load passes while a lower one fails; the threshold it gives is
  then uncertain. Two probes are evidence, not proof.
* **Waiting times leave out what never started** in the plain
  `wait_p99_ms` metrics, which a suite and the gate use. The studies
  use `wait_censored_p99_ms`, which counts the workloads still waiting
  at the end as having waited until then.
* **Hot spares are not replaced.** A gang whose spare took over from a
  failed GPU runs on with fewer spares than its policy asks for, which
  the invariants report at quality severity.
