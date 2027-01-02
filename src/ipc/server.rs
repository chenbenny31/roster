use std::sync::Arc; // shared ownership across tasks
use std::time::Duration; // for read timeout
use std::sync::atomic::Ordering;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader, BufWriter}; // read_line, write_all, flush
use tokio::net::UnixStream; // UNIX socket type
use tokio::time::timeout;

use crate::daemon::DaemonState;
use crate::executor::JobHandle;
use crate::ipc::protocol::{JobDetail, NodeInfo, NodeStatus, RunDetail, RunSummary, Request, Response};
use crate::paths::socket_path;
use crate::scheduler::log_path;
use crate::workflow::dag;
use crate::workflow::model::{JobState, WorkflowRun};
use crate::workflow::spec;

/// Handle one connection: read one req, dispatch, write one res, close; a Subscribe keeps it open as a stream
pub async fn handle_connection(mut socket: UnixStream, state: Arc<DaemonState>) {
    let (read_half, write_half) = socket.split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    let response = match read_request(&mut reader).await {
        Ok(Request::Subscribe) => return stream(&mut writer, state).await,
        Ok(request) => dispatch(request, state).await,
        Err(message) => Response::Error { message },
    };

    if let Err(error) = write_response(&mut writer, response).await {
        tracing::error!(?error, "write failed");
    }
}

/// Read one \n-sep JSON line with 5sec timeout
async fn read_request<R>(reader: &mut BufReader<R>) -> Result<Request, String>
where
    R: AsyncRead + Unpin,
{
    let mut line = String::new();
    let result = timeout(Duration::from_secs(5), reader.read_line(&mut line)).await;

    match result {
        Err(_elapsed) => Err("read timeout".into()),
        Ok(Err(io_error)) => Err(format!("io error: {}", io_error)),
        Ok(Ok(0)) => Err("client disconnected".into()),
        Ok(Ok(_)) => serde_json::from_str(line.trim())
            .map_err(|e| format!("deserialization error: {}", e)),
    }
}

/// Write one \n-sep JSON response and flush
async fn write_response<W>(writer: &mut BufWriter<W>, response: Response) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    let mut line = serde_json::to_string(&response).map_err(std::io::Error::other)?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await
}

/// A Subscribe: a snapshot of this daemon's jobs and readings, then the jobs that changed every 10 ms and the
/// readings every second, until the subscriber leaves or the daemon stops; one that falls a lap behind gets a
/// new snapshot instead of the events it missed
async fn stream<W>(writer: &mut BufWriter<W>, state: Arc<DaemonState>)
where
    W: AsyncWriteExt + Unpin,
{
    let mut receiver = state.events.subscribe(); // before the snapshot, so nothing between them is lost
    let mut laps = receiver.lap_count();
    let mut batch = tokio::time::interval(Duration::from_millis(10));
    let mut heartbeat = tokio::time::Instant::now();
    let snapshot = Response::Snapshot { jobs: state.job_updates().await, info: node_info(&state).await };
    if write_response(writer, snapshot).await.is_err() {
        return;
    }
    loop {
        batch.tick().await;
        if state.stopping.load(Ordering::Relaxed) {
            return;
        }
        let mut jobs = Vec::new();
        while let Some(event) = receiver.try_recv() {
            jobs.extend(state.job_update(&event).await);
        }
        let mut messages = Vec::new();
        if receiver.lap_count() != laps {
            laps = receiver.lap_count();
            messages.push(Response::Snapshot { jobs: state.job_updates().await, info: node_info(&state).await });
        } else if !jobs.is_empty() {
            messages.push(Response::Events { jobs });
        }
        if heartbeat.elapsed() >= Duration::from_secs(1) {
            heartbeat = tokio::time::Instant::now();
            messages.push(Response::Heartbeat { info: node_info(&state).await });
        }
        for message in messages {
            if write_response(writer, message).await.is_err() {
                return; // the subscriber left
            }
        }
    }
}

async fn handle_submit(spec_yaml: String, state: Arc<DaemonState>) -> Response {
    let spec = match spec::parse(&spec_yaml) {
        Ok(spec) => spec,
        Err(error) => return Response::Error { message: format!("yaml parse error: {}", error) },
    };


    if let Err(error) = dag::validate(&spec) {
        return Response::Error { message: format!("dag validate error: {}", error) };
    }

    // Fail fast if a job could never fit on any node, it would otherwise wait forever
    {
        let pools = state.pools.lock().await;
        for job in &spec.jobs {
            let options = job.resources.gpu_options();
            if !pools.iter().any(|pool| options.iter().any(|option| pool.could_fit(option))) {
                return Response::Error {
                    message: format!("job '{}' does not fit on any node: {:?}", job.id, job.resources),
                };
            }
        }
    } // lock released here before WorkflowRun created

    let run_id = uuid::Uuid::new_v4().to_string();
    let run_seq = state.run_counter.fetch_add(1, Ordering::Relaxed);
    let job_seq_start = state.job_counter.fetch_add(spec.jobs.len() as u64, Ordering::Relaxed);
    let run = WorkflowRun::new(run_id.clone(), run_seq, spec, job_seq_start);

    let seq_id = match state.store.upsert_run(&run).await {
        Ok(id) => id,
        Err(error) => return Response::Error { message: format!("could not save the run: {}", error) },
    };

    state.runs.lock().await.insert(run_id.clone(), run);

    Response::Submitted { run_id, seq_id: Some(seq_id) }
}

/// The one-shot `roster log` tail. Following starts at byte zero instead.
const LOG_BYTES: u64 = 1 << 20;

/// Keep byte offsets exact even when a chunk splits a line or a UTF-8 character.
async fn read_chunk(path: &std::path::Path, offset: u64) -> anyhow::Result<Vec<u8>> {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};

    let mut file = tokio::fs::File::open(path).await?;
    if offset > file.metadata().await?.len() {
        anyhow::bail!("log truncated while following");
    }
    file.seek(std::io::SeekFrom::Start(offset)).await?;
    let mut data = Vec::new();
    file.take(16 * 1024).read_to_end(&mut data).await?;
    Ok(data)
}

fn log_chunk(result: anyhow::Result<Vec<u8>>, terminal: bool) -> Response {
    match result {
        Ok(data) => Response::LogChunk { done: terminal && data.is_empty(), data },
        Err(error) => Response::Error { message: format!("cannot follow log: {error}") },
    }
}

/// A job's log, read by the node that ran it, so nobody needs to log in there
async fn handle_logs(state: &DaemonState, target: anyhow::Result<(String, String)>, offset: Option<u64>) -> Response {
    let (run_id, job_id) = match target {
        Ok(ids) => ids,
        Err(error) => return Response::Error { message: error.to_string() },
    };
    let job_rows = match state.store.list_jobs(&run_id).await {
        Err(error) => return Response::Error { message: format!("db error: {}", error) },
        Ok(rows) => rows,
    };
    let Some(job) = job_rows.into_iter().find(|j| j.job_id == job_id) else {
        return Response::Error { message: format!("job '{}' not found in run '{}'", job_id, run_id) };
    };
    let terminal = JobState::from_str(&job.state).is_some_and(|s| s.is_terminal());
    let Some(path) = job.log_path else {
        if offset.is_some() {
            if terminal {
                return Response::Error { message: format!("job is {} and has no log", job.state) };
            }
            return Response::LogChunk { data: vec![], done: false };
        }
        return Response::Error { message: "log not available yet".into() };
    };
    // the stored path names the node: its ssh target and a path under HOME, or a path on this machine
    let Some(node) = state.nodes.iter().find(|node| log_path(node, &run_id, &job_id).to_string_lossy() == path) else {
        return Response::Error { message: format!("the node that ran it is no longer in nodes.yaml; its log was {}", path) };
    };
    if let Some(offset) = offset {
        if node.ssh.is_none() {
            return log_chunk(read_chunk(std::path::Path::new(&path), offset).await, terminal);
        }
        let request = Request::ReadLog { run_id, job_id, offset };
        return match timeout(Duration::from_secs(8), node.request(request)).await {
            Ok(Ok(Response::LogChunk { data, .. })) => log_chunk(Ok(data), terminal),
            Ok(Ok(error @ Response::Error { .. })) => error,
            Ok(Ok(_)) => Response::Error { message: "unexpected worker log reply".into() },
            Ok(Err(e)) => Response::Error { message: format!("cannot read log on {}: {e}", node.name) },
            Err(_) => Response::Error { message: format!("log request to {} timed out", node.name) },
        };
    }
    match node.executor.tail(&run_id, &job_id, LOG_BYTES).await {
        Ok(text) => Response::Log { text },
        Err(error) => Response::Error { message: format!("can't read the log on {}: {}", node.name, error) },
    }
}

/// This machine's daemon: version, jobs, resources and live GPU readings
async fn node_info(state: &DaemonState) -> NodeInfo {
    let controlled = state.runs.lock().await
        .values()
        .flat_map(|run| run.jobs.values())
        .filter(|job| job.state == JobState::Running)
        .count();

    NodeInfo {
        version:      env!("CARGO_PKG_VERSION").into(),
        pid:          std::process::id(),
        socket:       socket_path().display().to_string(),
        running_jobs: controlled + state.worker.running().await,
        jobs_survive_restart: crate::executor::shell::scopes_available(),
        resources:    state.resources.clone(),
        gpu_health:   state.gpu_readings().await,
    }
}

async fn handle_info(state: Arc<DaemonState>) -> Response {
    Response::Info(node_info(&state).await)
}

/// The nodes this daemon places jobs on: each tunnel's last health check, the jobs placed there, free resources
async fn handle_nodes(state: Arc<DaemonState>) -> Response {
    // GPU readings: this machine's read now, other nodes' from their last health check
    let mut health = Vec::new();
    for node in &state.nodes {
        let node_health = node.health().await;
        let gpu_health = match &node.ssh {
            None => state.gpu_readings().await,
            Some(_) => node_health.info.as_ref().map(|info| info.gpu_health.clone()).unwrap_or_default(),
        };
        health.push((node_health, gpu_health));
    }
    let runs = state.runs.lock().await;
    let pools = state.pools.lock().await;

    let nodes = state.nodes.iter().zip(health).enumerate().map(|(index, (node, (health, gpu_health)))| {
        let running_jobs = runs.values()
            .flat_map(|run| run.jobs.values())
            .filter(|job| job.state == JobState::Running)
            .filter(|job| job.executions.iter().any(|execution| execution.node == index))
            .count();
        let pool = &pools[index];
        NodeStatus {
            name:           node.name.clone(),
            ssh:            node.ssh.clone(),
            online:         health.state.is_online(),
            state:          health.state.to_string(),
            since:          health.since,
            running_jobs,
            total:          pool.total.clone(),
            free_cpu:       pool.available_cpu,
            free_memory_mb: pool.available_memory_mb,
            holders:        pool.holders.clone(),
            gpu_health,
        }
    }).collect();
    Response::Nodes { nodes }
}

/// `roster gpu clear NODE GPU`: a card of this machine, or passed on through the named node's tunnel
async fn handle_clear_gpu(state: Arc<DaemonState>, node: Option<String>, gpu: u32) -> Response {
    if let Some(name) = node {
        let Some(target) = state.nodes.iter().find(|candidate| candidate.name == name) else {
            return Response::Error { message: format!("no node '{}', see `roster node ls`", name) };
        };
        if target.socket.is_some() {
            return target.request(Request::ClearGpu { node: None, gpu }).await
                .unwrap_or_else(|error| Response::Error { message: format!("node '{}': {}", name, error) });
        }
    }
    match state.resources.gpus.iter().find(|card| card.index == gpu) {
        Some(card) => {
            state.gpu_monitor.clear(card);
            Response::GpuCleared
        }
        None => Response::Error { message: format!("no GPU {} on this machine", gpu) },
    }
}

/// Save the request before replying or sending stops. The scheduler ends waiting jobs
/// and releases running jobs when they exit.
async fn handle_cancel(state: Arc<DaemonState>, run_id: String) -> Response {
    let run_id = match crate::ipc::protocol::parse_cancel_id(&run_id) {
        Ok(id) => id,
        Err(message) => return Response::Error { message: message.into() },
    };
    let mut running: Vec<(String, usize, JobHandle)> = Vec::new(); // (job id, node, handle)
    let mut waiting = 0;
    {
        let mut runs = state.runs.lock().await;
        let Some(run) = runs.get_mut(&run_id) else {
            drop(runs);
            // A retry after restart may find only the saved request.
            return match state.store.cancellation_time(&run_id).await {
                Ok(Some(_)) => Response::Cancelled { run_id, stopped: 0, waiting: 0, errors: vec![] },
                Ok(None) => Response::Error { message: format!("run '{}' not found or not active", run_id) },
                Err(error) => Response::Error { message: format!("could not check cancellation: {}", error) },
            };
        };
        if run.jobs.values().all(|job| job.state.is_terminal()) {
            return Response::Cancelled { run_id, stopped: 0, waiting: 0, errors: vec![] };
        }
        run.cancel_saves += 1;
    }

    // Allow other runs to proceed while SQLite commits.
    let saved = state.store.record_cancel(&run_id).await;
    {
        let mut runs = state.runs.lock().await;
        let Some(run) = runs.get_mut(&run_id) else {
            return Response::Error { message: format!("run '{}' left memory during cancellation", run_id) };
        };
        run.cancel_saves -= 1;
        if let Err(error) = saved {
            return Response::Error { message: format!("could not save cancellation: {}", error) };
        }
        for job in run.jobs.values_mut().filter(|job| !job.state.is_terminal()) {
            job.cancelling = true;
            if matches!(job.state, JobState::Running) {
                running.extend(job.executions.iter()
                    .filter_map(|execution| execution.handle.clone().map(|handle| (job.job_id.clone(), execution.node, handle))));
            } else {
                waiting += 1;
            }
        }
    }

    let mut stops = tokio::task::JoinSet::new();
    for (job_id, node, handle) in running {
        let state = state.clone();
        stops.spawn(async move { (job_id, node, state.nodes[node].executor.cancel(&handle).await) });
    }
    let mut stopped = 0;
    let mut errors = Vec::new();
    while let Some(joined) = stops.join_next().await {
        match joined {
            Ok((_, _, Ok(()))) => stopped += 1,
            Ok((job_id, node, Err(error))) => errors.push(format!("{} on {}: {}", job_id, state.nodes[node].name, error)),
            Err(error) => errors.push(format!("a stop task failed: {}", error)),
        }
    }
    Response::Cancelled { run_id, stopped, waiting, errors }
}

#[cfg(test)]
#[tokio::test]
async fn status_pairs_placement_with_the_declared_job() {
    use crate::resource::discovery::SystemResources;
    use crate::resource::pool::{Allocation, GpuAllocation};
    use crate::store::RunStore;
    use crate::workflow::model::Execution;

    let path = std::env::temp_dir().join(format!("roster-status-{}.db", uuid::Uuid::new_v4()));
    let store = RunStore::open(&path).await.unwrap();
    let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n  - id: eval\n    command: 'true'\n").unwrap();
    let mut run = WorkflowRun::new("run-1".into(), 0, spec, 0);
    let seq = store.upsert_run(&run).await.unwrap();
    let job = run.jobs.get_mut("train").unwrap();
    job.state = JobState::Running;
    let gpus = vec![GpuAllocation { index: 3, vram_mb: 8192 }];
    let allocation = Allocation { cpu: 1, memory_mb: 64, gpus };
    job.executions.push(Execution { node: 0, allocation, handle: None });
    store.upsert_job("run-1", job, Some("gpu-a")).await.unwrap();
    store.record_cancel("run-1").await.unwrap();
    let requested = store.cancellation_time("run-1").await.unwrap().unwrap();

    let resources = SystemResources { cpu_cores: 1, memory_mb: 64, gpus: vec![] };
    let (state, _) = DaemonState::new(resources, vec![], vec![], store);
    let overview = dispatch(Request::Ps, state.clone()).await;
    let Response::PsResult { runs } = overview else { panic!("expected overview") };
    assert_eq!(runs[0].cancel_requested_at.as_ref(), Some(&requested));

    let reply = dispatch(Request::Status { run_id: seq.to_string(), allow_job: false }, state.clone()).await;
    let Response::StatusResult { run } = reply else { panic!("expected run details") };
    let [train, eval] = run.jobs.as_slice() else { panic!("expected both jobs") };
    assert_eq!(run.cancel_requested_at, Some(requested));
    assert!(train.job_uuid.is_some() && eval.job_uuid.is_some());
    assert_ne!(train.job_uuid, eval.job_uuid);
    assert_eq!(train.job_uuid, runs[0].jobs[0].job_uuid);
    assert_eq!(eval.job_uuid, runs[0].jobs[1].job_uuid);
    assert_eq!(train.state, "Running");
    assert_eq!((train.job_id.as_str(), train.position), ("train", Some(1)));
    assert_eq!(train.node.as_deref(), Some("gpu-a"));
    assert_eq!(train.gpu_indices.as_deref(), Some(&[3][..]));
    assert_eq!((eval.job_id.as_str(), eval.position), ("eval", Some(2)));
    assert!(eval.node.is_none() && eval.gpu_indices.is_none());

    let id = eval.job_uuid.clone().unwrap();
    let request = Request::Status { run_id: id.clone(), allow_job: false };
    assert!(matches!(dispatch(request, state.clone()).await, Response::Error { .. }));
    let request = Request::Status { run_id: id, allow_job: true };
    let Response::StatusResult { run } = dispatch(request, state).await else { panic!("expected parent") };
    assert_eq!(run.run_id, "run-1");
    assert_eq!(run.jobs.len(), 2);
    std::fs::remove_file(path).unwrap();
}

#[cfg(test)]
#[tokio::test]
async fn shutdown_guards_submissions_and_launches_but_allows_status() {
    use crate::resource::discovery::SystemResources;
    use crate::resource::qualify::TestResult;

    // Pause each operation at its first pool lock, while it must still hold admission.
    async fn admitted(state: &Arc<DaemonState>, request: Request) -> Response {
        let pools = state.pools.lock().await;
        let (reply, ()) = tokio::join!(biased;
            dispatch(request, state.clone()),
            async {
                assert!(state.accepting.try_write().is_err());
                drop(pools);
            },
        );
        reply
    }

    let path = std::env::temp_dir().join(format!("roster-stop-{}.db", uuid::Uuid::new_v4()));
    let store = crate::store::RunStore::open(&path).await.unwrap();
    let resources = SystemResources { cpu_cores: 1, memory_mb: 1024, gpus: vec![] };
    let local = crate::node::NodeConfig { name: "local".into(), ssh: None, socket: None };
    let (nodes, pools) = crate::node::connect(vec![local], &resources).await.unwrap();
    let (state, _) = DaemonState::new(resources, nodes, pools, store);
    let submit = || Request::Submit {
        spec_yaml: "name: r\njobs:\n  - id: train\n    command: /dev/null/train\n".into(),
    };
    let Response::Submitted { run_id, .. } = admitted(&state, submit()).await else { panic!("expected submission") };
    let job = state.runs.lock().await[&run_id].jobs["train"].spec.clone();
    let launch = || Request::Launch { run_id: run_id.clone(), job: job.clone(), allocation: Default::default() };
    // The missing program is rejected before a process can start.
    assert!(matches!(admitted(&state, launch()).await, Response::Rejected { .. }));

    *state.accepting.try_write().unwrap() = false;
    for request in [launch(), Request::Info] {
        assert!(matches!(dispatch(request, state.clone()).await,
            Response::Stopping { pid } if pid == std::process::id()));
    }
    for request in [
        submit(),
        Request::Cancel { run_id: run_id.clone() },
        Request::Kill { run_id, job_id: "train".into() },
        Request::ClearGpu { node: None, gpu: 0 },
        Request::GpuQualified { index: 0, result: TestResult::Unknown("skipped".into()) },
    ] {
        assert!(matches!(dispatch(request, state.clone()).await,
            Response::Error { message } if message == "daemon is stopping"));
    }
    let Response::PsResult { runs } = dispatch(Request::Ps, state).await else { panic!("expected runs") };
    assert_eq!(runs.len(), 1);
    assert!(runs[0].cancel_requested_at.is_none());
    std::fs::remove_file(path).unwrap();
}

/// A socket accepted before shutdown may deliver its request after admission closes.
async fn dispatch(request: Request, state: Arc<DaemonState>) -> Response {
    // Keep status and logs available. New operations need admission by default.
    if matches!(request,
        Request::Ping | Request::Ps | Request::Status { .. } | Request::Logs { .. }
        | Request::Follow { .. } | Request::ReadLog { .. }
        | Request::LogByUuid { .. } | Request::Nodes | Request::Poll { .. } | Request::LogTail { .. }
    ) {
        return handle_request(request, state).await;
    }

    let accepting = state.accepting.read().await;
    if !*accepting {
        return match request {
            Request::Launch { .. } | Request::Info => Response::Stopping { pid: std::process::id() },
            _ => Response::Error { message: "daemon is stopping".into() },
        };
    }
    handle_request(request, state.clone()).await
}

async fn handle_request(request: Request, state: Arc<DaemonState>) -> Response {
    match request {
        Request::Ping => Response::Pong,
        Request::Submit { spec_yaml } => handle_submit(spec_yaml, state).await,
        Request::Ps => {
            match state.store.list_runs().await {
                Err(error) => Response::Error { message: format!("db error: {}", error) },
                Ok(rows) => Response::PsResult {
                    runs: rows.into_iter().map(|row| RunSummary {
                        seq_id: Some(row.seq_id),
                        run_id: row.run_id,
                        workflow_name: row.workflow_name,
                        status: row.status,
                        cancel_requested_at: row.cancel_requested_at,
                        jobs: row.jobs,
                    }).collect(),
                },
            }
        },
        Request::Status { run_id, allow_job } => {
            let parent = if allow_job {
                state.store.read_uuid(&run_id).await.map(|(run, _)| run)
            } else {
                state.store.read_run_id(run_id).await
            };
            let run_id = match parent {
                Ok(id) => id,
                Err(error) => return Response::Error { message: error.to_string() },
            };
            let (run_row, job_rows) = match state.store.run_snapshot(&run_id).await {
                Err(error) => return Response::Error { message: format!("db error: {}", error) },
                Ok(None) => return Response::Error { message: format!("run '{}' not found", run_id) },
                Ok(Some(snapshot)) => snapshot,
            };
            Response::StatusResult {
                run: RunDetail {
                    seq_id: Some(run_row.seq_id),
                    run_id: run_row.run_id,
                    workflow_name: run_row.workflow_name,
                    status: run_row.status,
                    created_at: run_row.created_at,
                    cancel_requested_at: run_row.cancel_requested_at,
                    // run_snapshot builds one detail per summary, in the same order.
                    jobs: job_rows.into_iter().zip(run_row.jobs).map(|(j, summary)| JobDetail {
                        position: summary.position,
                        job_id: j.job_id,
                        job_uuid: summary.job_uuid,
                        state: j.state,
                        node: summary.node,
                        gpu_indices: summary.gpu_indices,
                        exit_code: j.exit_code,
                        started_at: j.started_at,
                        ended_at: j.ended_at,
                        log_path: j.log_path,
                        reason: j.reason,
                    }).collect(),
                },
            }
        },
        Request::Logs { run_id, job_id } => {
            handle_logs(&state, state.store.read_log_ids(run_id, job_id).await, None).await
        },
        Request::LogByUuid { job_uuid } => {
            handle_logs(&state, state.store.read_job_uuid(&job_uuid).await, None).await
        },
        Request::Follow { id, offset } => {
            let target = match id.split_once('/') {
                Some((run, job)) => state.store.read_log_ids(run.into(), job.into()).await,
                None => state.store.read_job_uuid(&id).await,
            };
            handle_logs(&state, target, Some(offset)).await
        },
        Request::ReadLog { run_id, job_id, offset } => {
            if uuid::Uuid::try_parse(&run_id).is_err() || job_id.is_empty() || job_id.contains('/') {
                return Response::Error { message: "invalid log identifier".into() };
            }
            let path = crate::paths::job_log_path(&run_id, &job_id);
            log_chunk(read_chunk(&path, offset).await, false)
        },
        Request::Info => handle_info(state).await,
        Request::Nodes => handle_nodes(state).await,
        Request::ClearGpu { node, gpu } => handle_clear_gpu(state, node, gpu).await,
        Request::GpuQualified { index, result } => match state.resources.gpus.iter().find(|card| card.index == index) {
            Some(card) => {
                state.gpu_monitor.record_test(card, result);
                Response::Recorded
            }
            None => Response::Error { message: format!("no GPU {} on this machine", index) },
        },
        Request::Launch { run_id, job, allocation } => crate::worker::book_and_launch(&state, run_id, job, allocation).await,
        Request::Poll { run_id, job_id } => state.worker.poll(run_id, job_id).await,
        Request::Kill { run_id, job_id } => state.worker.kill(run_id, job_id).await,
        Request::LogTail { run_id, job_id, bytes } => state.worker.tail(run_id, job_id, bytes).await,
        Request::Cancel { run_id } => handle_cancel(state, run_id).await,
        Request::Subscribe => Response::Error { message: "a Subscribe is answered with a stream".into() },
    }
}

// tests

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::Lines; // AsyncBufReadExt comes from super
    use tokio::net::unix::OwnedReadHalf;
    use crate::event::JobEvent;
    use crate::resource::discovery::SystemResources;
    use crate::store::RunStore;

    #[tokio::test]
    async fn follow_drains_the_final_bytes_before_stopping() {
        let path = std::env::temp_dir().join(format!("roster-log-{}", uuid::Uuid::new_v4()));
        let size = 16 * 1024;
        std::fs::write(&path, vec![0xff; size + 1]).unwrap();
        assert_eq!(read_chunk(&path, 0).await.unwrap().len(), size);
        let last = log_chunk(read_chunk(&path, size as u64).await, true);
        assert!(matches!(last, Response::LogChunk { data, done: false } if data == [0xff]));
        let end = size as u64 + 1;
        assert!(matches!(log_chunk(read_chunk(&path, end).await, false), Response::LogChunk { done: false, .. }));
        assert!(matches!(log_chunk(read_chunk(&path, end).await, true), Response::LogChunk { done: true, .. }));
        assert!(read_chunk(&path, end + 1).await.is_err());
        std::fs::remove_file(path).unwrap();
    }

    async fn next(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> Response {
        let line = timeout(Duration::from_secs(3), lines.next_line()).await.unwrap().unwrap().unwrap();
        serde_json::from_str(&line).unwrap()
    }

    #[tokio::test]
    async fn a_subscriber_gets_a_snapshot_then_named_events_and_heartbeats_until_the_daemon_stops() {
        let path = std::env::temp_dir().join(format!("roster-stream-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let resources = SystemResources { cpu_cores: 1, memory_mb: 64, gpus: vec![] };
        let (state, sender) = DaemonState::new(resources, vec![], vec![], store);
        let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n").unwrap();
        state.runs.lock().await.insert("run-1".into(), WorkflowRun::new("run-1".into(), 3, spec, 9));

        let (client, server) = UnixStream::pair().unwrap();
        tokio::spawn(handle_connection(server, state.clone()));
        let (read_half, mut write_half) = client.into_split();
        write_half.write_all(b"{\"type\":\"Subscribe\"}\n").await.unwrap();
        let mut lines = BufReader::new(read_half).lines();

        let Response::Snapshot { jobs, .. } = next(&mut lines).await else { panic!("no snapshot first") };
        assert_eq!((jobs.len(), jobs[0].state.as_str()), (1, "Pending"));
        sender.send(JobEvent::new(3, 9, JobState::Running, 0));
        let Response::Events { jobs } = next(&mut lines).await else { panic!("no events") };
        assert_eq!((jobs[0].run_id.as_str(), jobs[0].job_id.as_str(), jobs[0].state.as_str()), ("run-1", "train", "Running"));
        assert!(matches!(next(&mut lines).await, Response::Heartbeat { .. }));

        state.stopping.store(true, Ordering::Relaxed);
        let end = timeout(Duration::from_secs(1), lines.next_line()).await.unwrap().unwrap();
        assert!(end.is_none()); // the stream ends when the daemon stops
    }
}