# Roster experiments

[Back to the README](../README.md) · [How scheduling works](scheduling.md)

The controller tests track which commands ran. The GPU tests supply synthetic device readings. The latency measurements exercise the event ring in one process. Each dataset answers a different question.

## Controller restarts

**Can a waiting job start again after the client sees a successful cancellation?**

A local CPU-only controller started from the same SQLite state for every trial. The target workflow had a queued job called `train` and a pending job called `eval` that depended on it. A separate workflow had one queued job called `control`. Each command appended a line to its own file, so a launch left evidence even if a job row was stale.

Each job requested two CPU slots. The test started the controller with one slot to keep the jobs waiting, cancelled the target run through the Unix socket and sent the controller `SIGKILL` immediately after the reply. It then restarted the controller with four slots and counted the lines in each file.

| Controller behavior | Trials where both cancelled jobs ran | Trials where the control ran once |
| --- | ---: | ---: |
| Reply before the next scheduler update | 6/6 | 6/6 |
| Commit the cancellation before replying | 0/6 | 6/6 |

In all twelve trials, the target job rows still read `Queued` and `Pending` at the crash. The difference was the run's `cancelled_at` timestamp. [Recovery](../src/daemon/recover.rs) now reads that field before the scheduler can admit either job. Waiting 500 ms before the kill hid the original bug on both builds.

The [19 trial records](cancellations.jsonl) label the earlier build `stock` (commit `b95355f`) and the revision `marker` (the source now in `cbdbf38`). The twelve `immediate` trials produced the table. The remaining records cover a delayed kill, deliberately stale job rows, a refused or blocked write and a second cancellation. `ran` counts execution markers. An absent key means zero. These are controlled timings, so 6/6 says nothing about how often a typical deployment would hit the window.

The regression below exercises the reply and reload through SQLite and a socket pair. The process experiment above also killed and restarted a daemon. Neither tests a power cut or establishes that an already dispatched worker stopped.

```bash
cargo test --locked --lib cancel_survives_restart_before_the_next_tick
```

## GPU occupancy

**What if a card reports memory use but the process query fails?**

A simulated NVML device exposed 8,192 MiB of memory. A compute process held 2,048 MiB. The test queued a one-GPU command that recorded `CUDA_VISIBLE_DEVICES` when it ran. Once the scheduler had seen the busy card, the simulated process query failed while total memory use stayed at 2,048 MiB.

| Observation | Old daemon | With the occupancy check |
| --- | ---: | ---: |
| Job waited while the busy process was visible | 4/4 | 4/4 |
| Command ran while process data was missing | 4/4 | 0/4 |

The earlier check substituted zero for missing process memory. The [current check](../src/resource/health.rs) requires both the process count and its memory total. In all four revised trials the job kept waiting when the process became visible again. It ran once when the card became idle.

The [eight records](occupancy.jsonl) preserve the test output with a build label added. `baseline` is the state before the query failed, `state` and `markers` describe the failed query interval, and `end` is the final observation. Q through Q3 are repeats. The test exercised the daemon with a simulated driver and a shell command. It did not put two CUDA workloads on a physical card.

```bash
cargo test --locked --lib missing_process_usage_blocks_new_work_but_keeps_the_holder
```

## Event delivery and CPU placement

**Should the benchmark pin its threads by default?**

The [broadcast ring](../src/broadcast.rs) has one writer and multiple readers. The writer publishes a job event into a slot and advances. Each reader tracks its own position. If the writer goes a full lap ahead, that reader loses events. The benchmark rejects runs with a lap.

An early implementation copied a slot while the writer could still change it. A second version check could detect that overlap but could not make the concurrent memory access valid. A Loom test exposed the race. Roster now stores each word in an atomic and checks the slot version around the read. The bounded test can be run separately.

```bash
LOOM_MAX_PREEMPTIONS=3 cargo test --locked --release --features loom --lib broadcast::loom_tests
```

### Three placements on the same Ryzen

The December 2026 experiment used an AMD Ryzen 9 9900X, Linux 7.3.9 and Rust 1.95.0. The processor exposed 12 physical cores in two groups of six. Each group shared one L3 cache. Simultaneous multithreading (SMT) provided two logical CPUs per core.

One publisher sent 1,000,000 events per second. Each of 11 readers spun waiting for new events, skipped the first 10,000 and recorded 10 million. The benchmark timestamped each event just before publication with `CLOCK_MONOTONIC_RAW` and recorded elapsed time in an HDR histogram per reader. It merged the histograms for each run, then took the median of the three runs at each percentile.

| Placement | Linux CPU IDs | p99 per run, ns | Median p99.9 |
| --- | --- | --- | ---: |
| Unpinned | All available | 772, 751, 761 | 5.711 µs |
| One thread on each physical core | 0–11 | 762, 762, 762 | 2.245 µs |
| Both hardware threads on six cores sharing one L3 | 6–11 and 18–23 | 200, 200, 200 | 2.897 µs |

The last layout recorded all 330 million expected deliveries across three runs. Each publication has 11 recipients, giving 11 million deliveries per second. This measures in-process observation only. A remote status command also depends on polling and SSH transport.

**Why the result changes.** Every reader checks slots the writer just updated. Keeping those threads in one cache group can reduce the cost of making a write visible across cores. The two pinned layouts also differ in how many physical cores they occupy and whether readers share execution resources. The table establishes the performance of those layouts. To isolate cache locality, compare six cores in one group with three cores in each group, using both hardware threads in each case. That comparison remains open.

The tradeoff is visible in the last column. Sharing one L3 gave the lowest p99, but using twelve separate cores gave a lower p99.9. At 100,000 events per second with 23 readers, median p99 rose to 518 µs unpinned and 760 µs pinned. A publisher plus 23 spinning readers occupied every logical CPU.

### Why the earlier Intel result differs

The earlier Intel Lunar Lake experiment assigned CPUs by index. It used one pinned trial against three unpinned trials at 100,000 events per second. For one, two and four readers, p50 and p99 were roughly 3–12 times higher with pinning. It did not select a shared cache group. Hardware, reader count and event rate also differed from the 11-reader Ryzen test. The Intel run cannot tell us whether core type, cache placement or other scheduling effects caused the slowdown.

The table preserves historical unpinned p99 ranges. The Intel values come from the README at commit `76b44fe`. The original Intel logs are unavailable here. The Ryzen column is from October 2026. In December the two-reader Ryzen repeat measured 190, 130 and 161 ns. The spread is a reason to report repeated runs.

| Readers at 100,000 events/s | Intel Lunar Lake | Ryzen 9 9900X |
| ---: | ---: | ---: |
| 1 | 129–131 ns | 80–90 ns |
| 2 | 154–159 ns | 210–311 ns |
| 4 | 976–1,215 ns | 170–180 ns |
| 7 | 5.8 µs and 262 µs, one invalid run | 481–722 ns |

At 64 readers the writer lapped readers in every historical run on both machines. Two of three October Ryzen runs with 23 readers also lost events. The stock benchmark uses unpinned threads by default and flags any lap explicitly. CPU affinity in this experiment applies only to benchmark threads. It does not select GPUs for jobs.

### Repeating the measurements

The [stock benchmark](../src/bin/bench_broadcast.rs) runs a fixed sweep. Check the CPU layout on the test machine before choosing logical CPU numbers.

```bash
lscpu --extended=CPU,CORE,SOCKET,NODE,CACHE
cargo run --locked --release --bin bench_broadcast
cargo run --locked --release --bin bench_broadcast -- --pin
```

The [39-run CSV](broadcast.csv) came from a separate driver built from the same source. It selected one configuration at a time, checked affinity calls and sample counts, recorded the achieved publication rate and woke the progress thread at completion. There were no laps or missing samples in those 39 runs. The stock sweep does not include the million-event profile.

To repeat the high-rate configuration in a scratch copy of the benchmark, keep the 4,096-slot ring and 10,000-event warmup. Set `MEASURED_CAP` to `10_000_000`. In `main`, replace the sweep from `let sweep_cap` through the final loop with this call.

```rust
let config = RunConfig {
    subscriber_count: 11,
    rate_per_sec: 1_000_000,
    label: "11 subscribers".into(),
};
run_config(&config, args.pin, &core_ids);
```

Check that both calls to `core_affinity::set_for_current` return true when pinning. The driver assigns the publisher the last CPU in the allowed list. On the measured Ryzen the commands below select the three layouts. Run each three times on an otherwise idle machine. Require 110,000,000 samples and no lap per run.

```bash
cargo build --locked --release --bin bench_broadcast
target/release/bench_broadcast
taskset -c 0-11 target/release/bench_broadcast --pin
taskset -c 6-11,18-23 target/release/bench_broadcast --pin
```

In the CSV, `free` means unpinned, `pin` selects consecutive CPUs starting at zero and `localcache` selects the last layout above. `rate` and `actual_rate` are publications per second. `events` counts measured publications and `observations` counts reader deliveries. Percentile columns are in nanoseconds. `worst_subscriber_p99_ns` reports the slowest individual reader's p99.
