# How Roster runs a workflow

[Back to the README](../README.md) · [Experiment records](experiments.md)

A **run** is one submission of a workflow. A **job** is a named command in that workflow. Use the run ID to check status or cancel the workflow. Use both IDs to fetch a job's output, for example `roster logs "$RUN_ID/train"`.

## From submission to a running process

1. The [controller](../src/ipc/server.rs) parses the YAML and [checks dependencies](../src/workflow/dag.rs). It rejects the submission if any job could never fit the configured inventory, even with every machine idle. A busy machine can still be a valid target.
2. The [store](../src/store/mod.rs) writes the run and its initial job rows in one SQLite transaction. The controller returns the run ID after the write succeeds.
3. The [scheduler](../src/scheduler/mod.rs) moves a job from `Pending` to `Queued` once its dependencies succeed. A failed prerequisite causes dependent work to be skipped. Ready jobs compete for resources. Submission order does not determine which job starts first.
4. [Placement](../src/resource/placement.rs) reserves resources on one eligible machine. Immediately before dispatch, the controller checks the live run again in case a cancellation arrived while another launch was in progress.
5. A local job goes straight to the [shell executor](../src/executor/shell.rs). For a remote job, the controller sends the command and allocation to the [worker](../src/worker.rs). The worker keeps the process handle and answers polls. Standard output and standard error go to the same file.

The command is a shell string run with `sh -c`. Use absolute paths for scripts and environments when a daemon starts from a different directory. A dependency orders commands. It does not move a checkpoint from the machine that trained the model to the one that evaluates it.

## Reading a resource request

| YAML field | Meaning | Default |
| --- | --- | ---: |
| `cpu` | CPU slots, based on logical processors | 1 |
| `memory_mb` | Host memory budget in MiB | 512 |
| `gpu` | Whole GPUs on one machine | 0 |
| `vram_mb` | Total GPU memory needed in MiB | 0 |

A request with both GPU fields zero runs on CPU. With an explicit card count, each card must have room for an equal share of the requested memory. A job requesting two GPUs and 40,000 MiB needs at least 20,000 MiB on **each** card. A 32,000 MiB card and an 8,000 MiB card cannot satisfy that request.

When only `vram_mb` is set, the [request parser](../src/workflow/spec.rs) tries 1, 2, 4 and 8 GPUs in that order. It searches all eligible nodes for each count before moving to the next. A single large card on a later node can therefore win over two smaller cards on the first. The program must handle the selected count itself.

The executor sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, limits `CUDA_VISIBLE_DEVICES` to the selected GPU indices and sets `ROSTER_GPUS` to their count. These settings help cooperating programs use the reserved devices. They do not prevent another process on the host from opening the GPU.

## Why a GPU can look idle and still be unavailable

Run `roster info local` or `roster info gpu-box` to inspect the node. Three checks answer different questions.

- **Who holds the card?** The [resource pool](../src/resource/pool.rs) records which run and job reserved each card. A job that asks for less than the full memory still holds the whole card.
- **Is it safe to start another process?** The [NVML monitor](../src/resource/health.rs) reads the compute process count and their combined memory usage. Missing data, at least 1,024 MiB of process memory or an idle throttling indication blocks a new launch. The threshold leaves room for small desktop processes. A missing reading also blocks a new qualification test.
- **Has the card passed a test?** The controller schedules [qualification](../src/resource/qualify.rs) as a separate job. A [CUDA test](../src/resource/cuda.rs) checks computation and memory. When `dcgmi` is installed, Roster also requires a passing DCGM diagnostic for that card. If no test can run, the outcome is `Unknown`. It revokes an earlier pass and preserves any saved quarantine.

The scheduler checks health roughly every two seconds. The launch path refreshes occupancy and throttling. It can still miss a new quarantine, and an older test can finish after a newer fault. These are known races. A successful test describes the card when it was tested.

## Remote machines and storage

`roster node add gpu-box` runs `roster enable` and `roster info --json` over noninteractive SSH. It saves the worker's socket path in the controller's node list. On restart, the [node manager](../src/node.rs) opens a tunnel for each remote worker. An unreachable configured host can prevent startup. If an established connection goes down, the controller stops placing work there and retries the connection.

Keep Roster's state local to each machine. Two daemons sharing the same home directory can open the same run database. Keep a shared dataset or checkpoint directory separate from this state.

| Path | Contents |
| --- | --- |
| `~/.config/roster/nodes.yaml` | Node order and SSH destinations |
| `~/.local/share/roster/roster.db` | Local SQLite run and job records |
| `~/.local/share/roster/runs/<run>/<job>.log` | Output on the machine that ran the command |
| `~/.local/share/roster/quarantine.json` | Saved GPU quarantines |
| `~/.local/share/roster/daemon.log` | Output from a daemon started directly with `roster start` |

`roster logs` reads up to the last 1 MiB. For the complete log, use the file on the worker. To remove a worker from future placement, let its jobs finish, run `roster node rm gpu-box` and restart the controller. Removing the entry leaves the remote service installed.

## Cancellation and recovery

For an active run, the controller pauses new placement and dispatch for that run while it writes the cancellation timestamp. Concurrent cancellation requests share this protection. The first saved timestamp survives retries. A failed write returns an error. After a successful write, the controller marks unfinished jobs for cancellation and sends stop requests to workers with known running jobs.

[Recovery](../src/daemon/recover.rs) restores unfinished runs before scheduling starts. A saved cancellation prevents a previously undispatched job from starting even when its job row still says `Queued` or `Pending`. The [restart experiment](experiments.md#controller-restarts) tests precisely that case.

When systemd user scopes are available, the local executor can look up the scope of a running job or read its recorded exit code after a daemon restart. Without a user manager, jobs run in process groups and reattachment is limited. A saved cancellation alone cannot tell the controller whether a worker started or stopped a process. A launch awaiting a reply can appear in the waiting count, and an earlier poll can overwrite a cancellation with `Failed`. Check the worker before rerunning a job whose launch was uncertain.
