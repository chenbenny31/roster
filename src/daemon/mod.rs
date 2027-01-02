use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Arc; // atomic reference counting for shared ownership across threads
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tokio::net::UnixListener;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::{Mutex, RwLock};
use tokio::task::JoinSet;
use tokio::time::{timeout, Duration};

mod recover;

use crate::broadcast::{self as spmc, SpmcSubscriber};
use crate::error::RosterError;
use crate::event::JobEvent;
use crate::ipc::server::handle_connection;
use crate::node::Node;
use crate::paths::db_path;
use crate::paths::{pid_path, socket_path};
use crate::resource::discovery::SystemResources;
use crate::resource::health::{GpuHealth, GpuMonitor};
use crate::resource::pool::{Allocation, ResourcePool};
use crate::scheduler;
use crate::store::RunStore;
use crate::worker::Worker;
use crate::ipc::protocol::JobUpdate;
use crate::workflow::model::{JobState, WorkflowRun};

/// Shared daemon state, accessed behind Arch<DaemonState>
pub struct DaemonState {
    pub(crate) accepting: RwLock<bool>, // Hold a read guard for work, a write guard to decide shutdown.
    pub runs:        Mutex<HashMap<String, WorkflowRun>>, // run_id: WorkflowRun
    pub nodes:       Vec<Node>,                // nodes.yaml order = first-fit order
    pub pools:       Mutex<Vec<ResourcePool>>, // same index as nodes
    pub resources:   SystemResources,          // this machine's inventory, reported by Info
    pub gpu_monitor: GpuMonitor,               // this machine's GPU readings, reported by Info
    pub requalify:   std::sync::Mutex<HashSet<(usize, u32)>>, // (node, GPU) a job on it was killed by a signal
    pub worker:      Worker,                   // runs jobs for controllers that use this machine as a node
    pub store:       RunStore,
    pub events:      SpmcSubscriber<JobEvent>, // Sync, Clone - IPC handlers call .subscribe()
    pub run_counter: AtomicU64, // fetch_add(1, Relaxed) at submit -> run_seq
    pub job_counter: AtomicU64, // fetch_add(n, Relaxed) at submit -> job_seq_start
    pub stopping:    AtomicBool, // set when the daemon starts shutting down, so Subscribe streams end
}

impl DaemonState {
    /// Returns the shared state plus the SpmcSender (must be moved into)
    /// SpmcSender is !Sync - cannot live in Arc<DaemonState>
    pub fn new(resources: SystemResources, nodes: Vec<Node>, pools: Vec<ResourcePool>, store: RunStore)
            -> (Arc<Self>, crate::broadcast::SpmcSender<JobEvent>) {
        let (sender, events) = spmc::channel(256);
        let gpu_monitor = GpuMonitor::open(&resources.gpus);
        let state = Arc::new(Self {
            accepting: RwLock::new(true),
            runs:        Mutex::new(HashMap::new()),
            nodes,
            pools:       Mutex::new(pools),
            resources,
            gpu_monitor,
            requalify:   std::sync::Mutex::new(HashSet::new()),
            worker:      Worker::default(),
            store,
            events,
            run_counter: AtomicU64::new(0),
            job_counter: AtomicU64::new(0),
            stopping:    AtomicBool::new(false),
        });
        (state, sender)
    }

    /// Where this machine's own cards are booked: its entry in nodes.yaml, the only one without ssh;
    /// None when this daemon places nothing here
    pub fn local_node(&self) -> Option<usize> {
        self.nodes.iter().position(|node| node.ssh.is_none())
    }

    /// A reservation may be based on an old reading. Recheck only the requested local cards.
    pub(crate) fn gpu_launch_blocker(&self, allocation: &Allocation) -> Option<String> {
        for gpu in &allocation.gpus {
            let Some(card) = self.resources.gpus.iter().find(|card| card.index == gpu.index) else {
                return Some(format!("GPU {} missing from inventory", gpu.index));
            };
            let readings = self.gpu_monitor.read(std::slice::from_ref(card));
            let Some(health) = readings.first() else {
                return Some(format!("GPU {} health unavailable", gpu.index));
            };
            if let Some(reason) = health.idle_blocker() {
                return Some(format!("GPU {}: {}", gpu.index, reason));
            }
        }
        None
    }

    /// This machine's GPU readings, each naming who holds the card here: what Info reports to controllers
    /// and this daemon's scheduler checks
    pub async fn gpu_readings(&self) -> Vec<GpuHealth> {
        let mut readings = self.gpu_monitor.read(&self.resources.gpus);
        if let Some(local) = self.local_node() {
            let pools = self.pools.lock().await;
            for health in &mut readings {
                health.held_by = pools[local].holders.get(health.index as usize).cloned().flatten();
            }
        }
        readings
    }

    /// The job an event of this daemon's ring is about: one of its own runs', or one another daemon placed here
    pub async fn job_update(&self, event: &JobEvent) -> Option<JobUpdate> {
        let state = event.state().as_str().to_string();
        let own = self.runs.lock().await.values()
            .find(|run| run.run_seq == event.run_seq)
            .and_then(|run| run.jobs.values()
                .find(|job| job.job_seq == event.job_seq)
                .map(|job| (run.run_id.clone(), job.job_id.clone())));
        if let Some((run_id, job_id)) = own {
            return Some(JobUpdate { run_id, job_id, state });
        }
        let (run_id, job_id) = self.worker.name_of(event.job_seq).await?;
        Some(JobUpdate { run_id, job_id, state })
    }

    /// Every job this daemon knows that hasn't ended: its own runs', and those other daemons placed here
    pub async fn job_updates(&self) -> Vec<JobUpdate> {
        let mut jobs: Vec<JobUpdate> = self.runs.lock().await.values()
            .flat_map(|run| run.jobs.values()
                .filter(|job| !job.state.is_terminal())
                .map(move |job| JobUpdate {
                    run_id: run.run_id.clone(),
                    job_id: job.job_id.clone(),
                    state:  job.state.as_str().into(),
                }))
            .collect();
        jobs.extend(self.worker.running_jobs().await.into_iter()
            .map(|(run_id, job_id)| JobUpdate { run_id, job_id, state: JobState::Running.as_str().into() }));
        jobs
    }
}

/// Entry point for `roster start --foreground`
/// enforce single instance, write PID file, bind socket, run until signal
/// `resources` is this machine's inventory, `nodes` and `pools` what the scheduler places on,
/// `qualify_every` how long after its last test an idle card is tested again
pub async fn run(resources: SystemResources, nodes: Vec<Node>, pools: Vec<ResourcePool>,
                 qualify_every: chrono::TimeDelta) -> anyhow::Result<()> {
    let _pid_lock = lock_pid_file(&pid_path())?; // held until run returns
    cleanup_stale_socket();
    crate::executor::shell::limit_jobs(resources.memory_mb);

    let store = RunStore::open(&db_path()).await?;
    tracing::info!(path = %db_path().display(), "databased opened");
    let (state, event_sender) = DaemonState::new(resources, nodes, pools, store);
    recover::take_back_runs(&state).await?;
    crate::worker::take_back_holds(&state).await?;

    let result = tokio::select! {
        r = listen(state.clone()) => r,
        _ = scheduler::run(state.clone(), event_sender, qualify_every) => Ok(()),
    };
    cleanup();
    result
}

/// Single instance: an exclusive flock on the pid file, held for the daemon's life;
/// the kernel drops it on any exit, even SIGKILL, so a file left by a crash never blocks a restart
fn lock_pid_file(path: &Path) -> anyhow::Result<fs::File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::OpenOptions::new().read(true).write(true).create(true).mode(0o600).open(path)?;

    // LOCK_NB: fail at once instead of waiting for the running daemon to exit
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let pid = fs::read_to_string(path).ok().and_then(|text| text.trim().parse().ok()).unwrap_or(0);
        return Err(RosterError::AlreadyRunning(pid).into());
    }
    file.set_len(0)?;
    write!(file, "{}", std::process::id())?;
    Ok(file)
}

/// Remove remain socket file from prev crash
fn cleanup_stale_socket() {
    let _ = fs::remove_file(socket_path()); // ignore err
}

/// Remove PID file and socket on clean shutdown
fn cleanup() {
    let _ = fs::remove_file(pid_path());
    let _ = fs::remove_file(socket_path());
}

/// Bind socket and accept conn until SIGTERM or SIGINT
/// spawned conn tasks are tracked in JoinSet and drained on shutdown
async fn listen(state: Arc<DaemonState>) -> anyhow::Result<()> {
    let socket = socket_path();

    if let Some(parent) = socket.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    // umask(0o077) before bind, socket inherits 0600
    unsafe { libc::umask(0o077) };

    let listener = UnixListener::bind(&socket)?;
    tracing::info!(?socket, "roster daemon listening");

    let mut sigterm = signal(SignalKind::terminate())?;
    let mut sigint = signal(SignalKind::interrupt())?;
    let mut join_set: JoinSet<()> = JoinSet::new();

    loop {
        tokio::select! {
            result = listener.accept() => {
                match result {
                    Ok((conn, _addr)) => {
                        let state = state.clone();
                        join_set.spawn(handle_connection(conn, state));
                    }
                    Err(error) => {
                        tracing::error!(?error, "accept failed");
                    }
                }
            }

            _ = sigterm.recv() => {
                tracing::info!("received SIGTERM, shutting down");
                break;
            }
            _ = sigint.recv() => {
                tracing::info!("received SIGINT, shutting down");
                break;
            }
        }
    }

    state.stopping.store(true, Ordering::Relaxed); // Subscribe streams end within 10 ms

    // drain in-flight conn with 5s timeout
    tracing::info!("draining in-flight connections");
    timeout(Duration::from_secs(5), async {
        while join_set.join_next().await.is_some() {}
    })
    .await
    .ok();

    Ok(())
}

// tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_lock_is_exclusive_and_ignores_a_stale_file() {
        let path = std::env::temp_dir().join(format!("roster-{}.pid", uuid::Uuid::new_v4()));
        fs::write(&path, "1").unwrap(); // left by a crash; pid 1 is alive but not a roster daemon
        let held = lock_pid_file(&path).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), std::process::id().to_string());
        assert!(lock_pid_file(&path).is_err()); // a second daemon is refused
        drop(held);
        assert!(lock_pid_file(&path).is_ok()); // the lock goes away with its holder
        fs::remove_file(&path).unwrap();
    }
}
