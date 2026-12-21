# topsched-runtime

The runtime layer of the topsched scheduler behind one crate.

The scheduling core decides; the runtime layer runs it for real. Depending
on `topsched-runtime` is depending on all four runtime crates at versions
that belong together:

| Crate | Here as | What it is |
| --- | --- | --- |
| `topsched-store` | `store` | The cluster state store: a versioned key-value store with transactions, watches and leases. |
| `topsched-engine` | `engine` | The engine: mirrors the store, holds the leader lease, runs cycles and commits what they decide. |
| `topsched-proto` | `proto` | The wire format: the gRPC API in protobuf, and its conversions to and from the core types. |
| `topsched-api` | `api` | The network front door: one service layer over gRPC and over REST with Server-Sent Events. |

The scheduling core is here as `core`, and `prelude` has the types most
code needs for one glob import.

On top of them the crate adds what no runtime crate owns: a typed client,
an embedded runtime, test fixtures, and the integration tests of the layer.

## Features

| Feature | Default | What it adds |
| --- | --- | --- |
| `client` | yes | `client::RuntimeClient`: a typed client of the gRPC API, in core types, with retries that are safe and streams that resume. |
| `embedded` | no | `embedded::SteppedRuntime` and `embedded::LiveRuntime`: store, engine and API in one process. |
| `testing` | no | `testing`: clusters, tenants and seeded workloads, and the `AutoAgent`. It brings `embedded` with it: one feature for whoever tests against the runtime layer. |
| `redb` | no | Lets a `LiveRuntime` keep its state in a redb database file. |

## Quick start

```text
cargo run --example quickstart --features testing
```

starts a runtime in this process, hands in three workloads, prints the
scheduler's decisions until all three run, prints the cluster's status and
shuts down:

```text
gRPC  http://127.0.0.1:46783
HTTP  http://127.0.0.1:41783
submitted w-1-0: 16 GPUs, at revision 16
submitted w-1-1: 64 GPUs, at revision 17
submitted w-1-2: 8 GPUs, at revision 20
cycle   2  Placed              w-1-0
cycle   3  Placed              w-1-2
cycle   3  Placed              w-1-1
cycle   5  LifecycleAdvanced   w-1-1     allocation w-1-1-c3 is fabric-ready
...
cycle  16  LifecycleAdvanced   w-1-0     allocation w-1-0-c2 is running
           w-1-0 runs
cluster: leader true (epoch 13), 3 running, 0 pending, revision 45
         488 of 576 gb200 GPUs free, on 144 nodes
shut down cleanly in 13ms
```

The same in a few lines:

```rust,no_run
use topsched_runtime::embedded::{AgentBehaviour, LiveConfig, LiveRuntime};
use topsched_runtime::prelude::*;
use topsched_runtime::testing::{BootstrapBundle, ClusterPreset, WorkloadFactory};

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let bundle = BootstrapBundle::standard(ClusterPreset::Nvl72Su);
let runtime = LiveRuntime::start(LiveConfig {
    bundle: Some(bundle.clone()),
    agent: Some(AgentBehaviour::default()),
    ..LiveConfig::default()
})
.await?;

let client = runtime.client().await?;
let mut factory = WorkloadFactory::new(&bundle, 1);
let (id, _) = client.submit(factory.training(16, 4, 1, None)?).await?;
client
    .wait_for_phase(&id, WorkloadPhase::Running, std::time::Duration::from_secs(30))
    .await?;
runtime.shutdown().await;
# Ok(())
# }
```

## The client

`RuntimeClient` has one method per RPC, in core types: `submit`,
`withdraw`, `workload`, `workloads`, `resize`, `preview`, `explain`,
`queue_status`, `cluster_status`, `notices`, `decisions`, and for an
administrator `bootstrap`, `topology`, `domain`, `allocations`,
`reservations`, `push_signal`, `set_health`, `inject_fault`,
`trigger_cycle`, `policy`, `set_policy` and `metrics`.

* **Errors** are `ClientError`, read off the detail the server puts in a
  status: `NotFound`, `AlreadyExists`, `FailedPrecondition`, `NotLeader`
  and the rest.
* **Retries** follow a `RetryPolicy`, with full jitter from a seeded
  generator, and only where asking again is safe. A submission whose
  answer was lost is found again by its spec hash and never made twice.
* **Lists** are `Pages<T>`, which follow the page tokens.
* **Streams** are subscriptions that reconnect, resume from the last cycle
  they saw, drop repeats, and say exactly what they missed (`Gap`) when
  the server no longer holds it.

## The embedded runtime

| | `SteppedRuntime` | `LiveRuntime` |
| --- | --- | --- |
| What runs | A store in memory and an `EngineCore`, stepped by the caller. | An `ApiServer` with its engine, on loopback sockets. |
| Time | A manual clock. | The wall clock, or a manual clock moved with `advance`. |
| Store | Memory. | Memory, or a redb file (`redb`). |
| Use it to test | *what the scheduler does*: exactly and repeatably. Two runs made the same way write the same `EventLog`, byte for byte. | *what a client sees*: over real connections, with crashes (`kill`), failover (`start_pair`) and a stalled leader (`pause_writes`). |

Both take an optional `AutoAgent`: a stand-in for the fabric controllers
and node agents of a real cluster, which reports the fabric ready, binds,
starts, finishes after a workload's expected runtime, acknowledges
checkpoints and confirms releases, each after a seeded delay. It sees only
what a controller could see: allocations as the store has them, and the
notices the engine sends.

## Test fixtures

`testing` has `ClusterPreset` (from 16 GPUs to 20 480), `TenancyPreset`
(two tenants, two projects, three queues with weights 1, 2 and 4, three
priority classes), `BootstrapBundle`, which turns them into a bootstrap,
and `WorkloadFactory`, which makes workloads by hand or at random from a
`WorkloadMix`. Everything is the same for the same seed, IDs included:
`w-{seed:x}-{n}`.

## Tests

```text
cargo test -p topsched-runtime --all-features
```

runs everything. The suites, and what they hold the layer to:

| Suite | What it asserts |
| --- | --- |
| `client`, `retry_safety`, `stream_integrity` | The client SDK against a real server, a layer that injects faults and a proxy that cuts connections: nothing done twice, nothing lost from a stream. |
| `embedded_stepped`, `embedded_determinism`, `embedded_scale`, `embedded_live` | The embedded runtimes: byte-identical event logs, step times on 20 480 GPUs, crash and failover of a live runtime. |
| `end_to_end` | A stepped scenario on two NVL72 scalable units with a mixed stream, a rack fault, a reservation, a preemption and a requeue; random stepped runs with withdrawals, resizes and faults; a live scenario through the client alone; REST spot checks. The invariants are checked on the store after every step. |
| `recovery` | A live runtime on a redb file, killed at 200 random points and started again: nothing accepted is lost, nothing committed is left half way, and every restart settles. |
| `failover` | A pair whose leader stalls, over 50 seeds: the other leads within `ttl + reaper_every`, epochs go up, no write of the deposed leader succeeds, clients are told `NotLeader`. |
| `soak` | 100 000 workloads through a stepped runtime on 20 480 GPUs, and twenty clients against a live runtime for ten minutes: nothing grows, nothing slows down. |

### The invariants

`tests/common/invariants.rs` has `assert_invariants(store, at)`, which
reads the store directly at one revision and returns every violation it
finds:

1. every GPU claim names the one occupying allocation that holds that GPU,
   and every GPU of an occupying allocation is claimed by it;
2. no GPU is held by two allocations;
3. no workload has two live allocations;
4. every Running workload's record names an allocation that exists,
   occupies and is the workload's;
5. for every queue and GPU model, what the Running records charge the
   queue with is what their allocations hold, and is within the queue's
   limit;
6. every Active reservation belongs to a Pending workload.

### The long ones

Three suites take minutes to hours, and can be made shorter from the
environment. Unset, they run at full size.

| Variable | Default | Suite |
| --- | --- | --- |
| `TOPSCHED_RECOVERY_CRASHES` | 200 | `recovery`: crash points. |
| `TOPSCHED_FAILOVER_SEEDS` | 50 | `failover`: seeds. |
| `TOPSCHED_SOAK_WORKLOADS` | 100 000 | `soak`, stepped: workloads that finish. |
| `TOPSCHED_SOAK_SECS` | 600 | `soak`, live: seconds of real time. |

The stepped soak is the longest by far in an unoptimised build. Run it
optimised:

```text
cargo test --release -p topsched-runtime --all-features --test soak -- --nocapture
```

or small, with the rest of the suite:

```text
TOPSCHED_SOAK_WORKLOADS=2000 TOPSCHED_SOAK_SECS=30 \
    cargo test -p topsched-runtime --all-features
```

## What to know

* **Nothing removes what has ended.** No runtime crate deletes the record
  of a workload that has ended, or compacts the history the store keeps.
  A deployment needs a housekeeping job that does; the soak tests carry
  their own (`housekeep` in `tests/soak.rs`) and measure that nothing
  else is left behind. The engine's index of last decisions, which
  `explain` reads, likewise keeps an entry for every workload it has ever
  decided on.
* **A bound allocation has no timeout.** The policy's lifecycle timeouts
  take back an allocation whose fabric is not reported ready
  (`fabric_ready_timeout`) or whose processes are not reported bound
  (`bind_timeout`). One that is bound and never reported started stays
  bound until somebody says it has started.
* **Signals are not durable.** A signal an engine has taken in and not yet
  acted on is lost if the engine is killed or deposed. The `AutoAgent`
  begins again from what the store shows when the leader changes; a real
  controller has to do the same.
* **`WorkloadPhase::Running`** is reported as soon as a workload holds an
  allocation, before the allocation has started. To know that it has
  started, look at the allocation's state.
