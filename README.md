# topsched

A topology-aware gang scheduler for GPU clusters, written in Rust.

topsched decides when AI workloads run and exactly where they land: which GPUs, NVLink domains, NIC rails and uplink bandwidth each job gets. It commits each decision all-or-nothing, so a gang of ranks is either fully placed or not placed at all.

It runs as a standalone system against simulated clusters, so you can test and experiment without real hardware. 


## Features

- **Gang scheduling:** every rank of a job is placed, or none is.
- **Topology-aware placement:** respects NVLink domains, PCIe/NUMA affinity, NIC rails, leaves, spine groups and fabric planes.
- **Fair sharing:** hierarchical queues, quotas, dominant-resource fairness, borrowing and lending.
- **Large-job protection:** reservations, backfill, aging and checkpoint-aware preemption.
- **Training and inference:** tight placement for training gangs, plus a low-latency fast path for inference replicas.
- **Health-aware:** avoids degraded or failed GPUs, links and planes, and selects hot spares.
- **Explainable:** every placement or pending job carries a reason trail.
- **Deterministic simulation:** seeded, replayable runs with fault injection.

## Workspace layout

| Layer | Facade crate | Member crates |
| --- | --- | --- |
| `core/` | `topsched-core` | `model`, `topology`, `index`, `admission`, `placement`, `perfmodel`, `cycle` |
| `runtime/` | `topsched-runtime` | `store`, `engine`, `proto`, `api` |
| `simulation/` | `topsched-sim` | `simulator`, `testkit` |
| `tools/` | `topsched-tools` | `viz`, `cli`, `bench` |


## Getting started

Requirements: a recent stable Rust toolchain.

```sh
git clone https://github.com/Weebad123/Topsched.git topsched
cd topsched
cargo build --workspace
cargo test --workspace
```

## Usage

The commands below show the planned `topsched` CLI.

```sh
# Run a simulated scenario and watch placements live
topsched sim run scenarios/nvl72-mixed.yaml --seed 42 --viz

# Replay a run exactly from its seed
topsched replay --seed 42

# Start the scheduler with its gRPC/REST API
topsched serve --config topsched.toml

# Submit a workload and ask why it was or wasn't placed
topsched submit workloads/train-1024.yaml
topsched explain <workload-id>

# Inspect a cluster topology
topsched topo inspect scenarios/clusters/hgx-superpod.yaml
```

## Testing

- `cargo test --workspace` runs unit, property and golden-placement tests.
- Simulation tests check invariants on every step, including no double allocation, all-or-nothing gangs, quota and bandwidth limits, and determinism.
- `cargo bench -p topsched-bench` reports placement latency and quality against a naive packer.


