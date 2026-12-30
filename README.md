<h1 align="center">
  <img src="docs/roster.svg" width="320" alt="Roster">
</h1>

<p align="center">
  <strong>A lightweight, single-binary GPU scheduler built for atomic, durable job control.</strong><br>
  One queue across your machines over SSH.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#architecture">Architecture</a> · <a href="#live-updates">Live updates</a> · <a href="#benchmarks--experiments">Experiments</a> · <a href="#roadmap">Roadmap</a>
</p>

## Overview

Roster fills the gap between managing GPU jobs by hand over SSH and running a Kubernetes or Slurm cluster. If your team shares four GPUs across two Linux workstations, you can stop checking both machines for a free card and coordinating turns in chat. Run the same binary on each machine and submit to one queue. Each machine keeps its own SQLite database.

**The design goal is atomic, durable scheduling from submission to GPU release.** Every change to the queue, a job's state or a GPU reservation should take effect in full or leave the previous state intact. Once Roster confirms a decision, restarting the controller or worker should never undo it.

Say you submit the [training example](examples/train-and-eval.yaml) before going home. This **run** contains three **jobs**. Preprocessing runs first. Training needs 12,000 MiB on one GPU. Worker A has two free 8 GiB cards. Worker B has a free 8 GiB card and a busy 24 GiB card. Roster waits for the larger card, starts training when it becomes available and runs evaluation only if training succeeds.

**What works today.** The controller commits the entire workflow in one SQLite transaction before returning a run ID. If saving the third job fails, the first two never enter the queue. If you cancel while training waits, the controller saves that decision before replying. Even an immediate controller restart leaves training and evaluation cancelled.

**What remains.** A worker can start training and lose its SSH connection before the controller receives a reply. Recovering that launch without starting a second copy is still in progress.

## Key Findings

- **A controller crash could undo a confirmed cancellation.** We killed the controller immediately after its reply. Both waiting jobs came back and ran in all six trials. We moved the SQLite commit ahead of the reply and repeated the test six times. Neither job ran.
- **A missing GPU reading could look like an idle card.** A simulated GPU had 2 GiB in use when its process query failed. The old scheduler launched a job in all four trials. With the occupancy check, all four jobs waited until the GPU was idle.
- **Thread placement cut 99th-percentile latency from 761 to 200 ns.** One writer published a million events per second to 11 readers inside one process. The lowest p99 came from putting all 12 threads on six cores sharing one L3 cache.

## Architecture

![A controller with its own SQLite database connects over SSH to two workers. Each worker has a local SQLite database, a job event ring and two GPUs. Worker B reserves its 24 GiB card for training.](docs/architecture.svg)

The CLI talks to the controller over a Unix socket. One SSH tunnel per worker carries launch requests, status checks, stop requests and log reads. There is no separate database server to install or additional network port to open.

Each daemon opens its own `~/.local/share/roster/roster.db`. For the training job above, those files contain different records.

| Machine | What it records for this run | How it uses that information |
| --- | --- | --- |
| Controller | Workflow, jobs, placement and cancellation | Rebuilds the queue before dispatch resumes. |
| Worker A | No GPU reservation for this run | Both 8 GiB cards remain available. |
| Worker B | The run ID, job ID and GPU allocation in `holds` | Checks for the process or its exit record after a restart. |

The controller can also run jobs locally. If several controllers share a worker, the worker checks its own reservations before accepting a launch. A second request for a card already held by another job gets a busy response.

### Live updates

Each daemon has a **single-producer, multiple-consumer (SPMC) [broadcast ring](src/broadcast.rs)**. The scheduler publishes a job transition once. Each reader advances independently, so a slow monitor can fall behind without holding up the scheduler.

The ring holds 256 events. A Loom test caught a race when the writer reused a slot during a read. The ring now uses per-word atomics and checks the slot version around each read. If a reader falls a full lap behind, the stream sends a new snapshot. Intermediate events can be lost.

The development build's `Subscribe` interface starts with a snapshot, checks for job changes every 10 ms and sends a heartbeat with node and GPU readings every second. The controller still polls workers for job status. Check the individual job state when reading `roster status`. The run may show `Running` while its only job is still `Queued`. For live status today, use `watch -n 1 roster status "$RUN_ID"`. The built-in `roster watch` is on the [roadmap](#roadmap).

## Design Decisions

### Commit before replying

Suppose you notice a mistake in the dataset and cancel a workflow. The training job is `Queued` and evaluation is `Pending`. The controller confirms the cancellation, then crashes before either job row changes.

On restart, the controller reads `runs.cancelled_at` before the scheduler can dispatch work. The timestamp applies to the entire run, including both jobs with stale states. The [restart experiment](docs/experiments.md#controller-restarts) reproduced this exact timing.

While SQLite commits, the scheduler pauses new dispatches for that run. Other runs can still progress. A failed write returns an error. Retrying a saved cancellation preserves the original timestamp.

### Reserve the GPU where the job runs

A request that no machine can satisfy fails at submission. A request that fits a busy GPU waits. For a single GPU, the controller picks the first online machine with enough CPU slots, host memory and an eligible card.

The worker checks occupancy and throttling again immediately before launch. If the process count or memory reading is missing, or compute processes hold at least 1,024 MiB in total, a new job must wait. A job that already holds the card keeps it.

A separate qualification job tests an idle GPU. It can run a CUDA computation and memory check. When `dcgmi` is installed, its diagnostic must pass too. If no test can run, the result is `Unknown`. A passing card can take new jobs without repeating the full test before every launch.

### Keep the reservation until the process exits

When you cancel a running job, the controller asks the worker to stop it. The worker releases the reservation when it observes the exit. If the worker restarts, it uses saved holds and evidence from the operating system to find jobs that survived.

The worker writes its reservation separately. If that write fails, the worker currently logs a warning and can still launch the job. It may forget the reservation after a restart.

## Quick Start

From the repository root on 64-bit Linux with Rust, Cargo and a C compiler installed, try the [two-job CPU example](examples/cpu-only.yaml).

```bash
cargo build --locked --bin roster
export PATH="$PWD/target/debug:$PATH"
roster start
roster submit examples/cpu-only.yaml
```

Copy the ID from `Submitted { run_id: "..." }` or find it with `roster ps`.

```bash
RUN_ID="paste-your-run-id-here"
roster status "$RUN_ID"
roster logs "$RUN_ID/world"
```

Once both jobs show `Succeeded`, the log prints `world`. Run `roster stop` when finished.

<details>
<summary><strong>Submit your own Python training script to a GPU worker</strong></summary>

Build with `cargo build --locked --bin roster --features nvml` on both machines. The worker needs an NVIDIA driver, a systemd user session and `roster` on its noninteractive SSH path. Keep Roster's home directories separate. After stopping the CPU example, replace `gpu-box` with your SSH alias.

```bash
roster start
roster node add gpu-box
roster restart
roster node ls
roster info gpu-box
```

Adding the worker enables its user service. Restarting the controller loads the new node list. The CLI accepts YAML through `roster submit <FILE>`. To run one script without saving a file, use standard input.

```bash
roster submit /dev/stdin <<'YAML'
name: training
jobs:
  - id: train
    command: python3 pytorch.py
    resources: {gpu: 1, vram_mb: 12000}
YAML
```

Supply `pytorch.py` and its environment on each eligible host. Use absolute paths if the daemon starts in a different directory. Set `RUN_ID` to the new ID and use `roster logs "$RUN_ID/train"` for output or `roster cancel "$RUN_ID"` to cancel.

</details>

## Benchmarks / Experiments

### Job recovery and GPU admission

| Failure observed | Before | After | Data |
| --- | ---: | ---: | --- |
| Cancelled jobs ran after a controller restart | 6/6 | 0/6 | [Controller trials](docs/cancellations.jsonl) |
| A job launched with GPU process data missing | 4/4 | 0/4 | [Simulated readings](docs/occupancy.jsonl) |

Waiting 500 ms before killing the controller hid the original bug. A control job ran exactly once in every trial. The GPU test held memory use constant while the process query failed. Neither experiment estimates how often these faults occur.

We also tested the [diagram](#architecture) with three daemons on one host, simulated GPU readings and local sockets standing in for SSH. A Python script printed its assigned GPU. Only Worker B recorded the reservation. Two subscribers on the controller and two on B each saw the job start and finish.

### SPMC event delivery

On a Ryzen 9 9900X, one writer published a million events per second to 11 readers. Each row is the median of three runs with 110 million measured deliveries per run. We combined all reader histograms.

| Thread placement | p99 | p99.9 |
| --- | ---: | ---: |
| Linux default | 761 ns | 5.711 µs |
| 12 physical cores across two L3 caches | 762 ns | 2.245 µs |
| 6 cores sharing one L3, two threads per core | 200 ns | 2.897 µs |

The last layout changed both cache placement and the use of sibling threads. Their individual effects remain unknown. The [experiment notes](docs/experiments.md#event-delivery-and-cpu-placement) compare these layouts with an earlier pinning test that slowed down. See the [individual runs](docs/broadcast.csv). The benchmark excludes the stream's batching interval and SSH latency.

## Limitations

- **Recovery.** A launch already in flight can still start after cancellation. Check the worker before submitting a replacement. A delayed status poll can also report a cancelled job as failed.
- **Connectivity.** An unreachable worker can prevent controller startup. If an established connection drops, Roster stops placing jobs there and tries to reconnect.
- **Isolation.** Use Roster with trusted users. CPU and RAM requests guide placement. External programs can still open a reserved GPU. Jobs run with the daemon's environment and working directory.
- **GPU health.** A newly quarantined GPU can still receive work before the scheduler sees the change. An older qualification result can clear a newer quarantine.
- **Queue order.** A stream of small jobs can keep a larger job waiting indefinitely.

### Roadmap

The goal is fully atomic and durable scheduling across controller and worker restarts. The first milestone focuses on one exclusive GPU per training job.

- [ ] Submit a command directly with `roster run -- python3 pytorch.py`.
- [ ] Show live jobs, GPU holders and worker health with `roster watch` and follow logs with `roster logs --follow`.
- [ ] Give blocked jobs a reason and prevent starvation in an ordered queue.
- [ ] Close the remaining cancellation and GPU quarantine races.
- [ ] Persist worker launches before starting processes and reconcile lost replies without launching a second copy.
- [ ] Read worker event streams over existing SSH tunnels and verify GPU identity before reuse.
- [ ] Make best-fit placement the default and account for CPU and memory locality around each GPU.
- [ ] Check model readiness and measure how training and inference jobs interact on shared machines.

## Documentation

- [Scheduling and recovery](docs/scheduling.md) covers resource requests, GPU eligibility, storage paths and worker setup.
- [Experiment notes](docs/experiments.md) include failure cases, regression commands and the raw measurements.
- [License](LICENSE) · GPL-3.0
