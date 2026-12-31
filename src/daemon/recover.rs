//! On restart, waiting jobs resume unless the run has a saved cancellation.
//! Running jobs keep their resources while polled. A job that cannot be reattached ends as Interrupted.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use chrono::{DateTime, Utc};

use crate::daemon::DaemonState;
use crate::executor::shell::ShellExecutor;
use crate::executor::JobHandle;
use crate::resource::pool::{Allocation, Holder};
use crate::store::{JobRecord, SavedJob};
use crate::workflow::model::{Execution, JobInstance, JobState, WorkflowRun};
use crate::workflow::spec::WorkflowSpec;

/// Runs before the listener and the scheduler start, so placement already counts what running jobs hold
pub async fn take_back_runs(state: &Arc<DaemonState>) -> anyhow::Result<()> {
    for saved in state.store.unfinished_runs().await? {
        let spec: Option<WorkflowSpec> = saved.spec_json.as_deref().and_then(|json| serde_json::from_str(json).ok());
        let Some(spec) = spec else {
            // stored by an earlier release, without its spec: nothing to rebuild it from
            for job in &saved.jobs {
                if JobState::from_str(&job.row.state).is_some_and(|job_state| !job_state.is_terminal()) {
                    state.store.interrupt(&saved.run_id, &job.row.job_id).await?;
                }
            }
            continue;
        };

        let run_seq = state.run_counter.fetch_add(1, Ordering::Relaxed);
        let job_seq = state.job_counter.fetch_add(spec.jobs.len() as u64, Ordering::Relaxed);
        let mut run = WorkflowRun::new(saved.run_id.clone(), run_seq, spec, job_seq);
        if let Some(created_at) = parse_time(&saved.created_at) {
            run.created_at = created_at;
        }

        let mut pools = state.pools.lock().await;
        for saved_job in &saved.jobs {
            let Some(job) = run.jobs.get_mut(&saved_job.row.job_id) else { continue };
            restore(job, &saved_job.row);
            if job.state != JobState::Running {
                continue;
            }
            match reattach(state, &saved.run_id, saved_job).await {
                Some(execution) => {
                    pools[execution.node].book(&Holder::new(&saved.run_id, &job.job_id), &execution.allocation);
                    tracing::info!(run_id = %saved.run_id, job_id = %job.job_id, node = %state.nodes[execution.node].name,
                                   "took back a running job");
                    job.executions = vec![execution];
                }
                None => {
                    tracing::warn!(run_id = %saved.run_id, job_id = %job.job_id, "running job not found again -> Interrupted");
                    job.state = JobState::Interrupted;
                    job.ended_at = Some(Utc::now());
                    state.store.interrupt(&saved.run_id, &job.job_id).await?;
                }
            }
        }
        drop(pools);
        // The cancellation can be newer than the job rows.
        if saved.cancelled_at.is_some() {
            for job in run.jobs.values_mut() {
                if matches!(job.state, JobState::Pending | JobState::Queued) {
                    job.cancelling = true;
                }
            }
        }
        state.runs.lock().await.insert(saved.run_id.clone(), run);
    }
    Ok(())
}

/// A running job's execution again: its node by name, what it held there, and a handle to poll it by;
/// None when its node is no longer in nodes.yaml, or on this machine nothing of the job is left
async fn reattach(state: &DaemonState, run_id: &str, saved: &SavedJob) -> Option<Execution> {
    let node = state.nodes.iter().position(|node| Some(node.name.as_str()) == saved.node.as_deref())?;
    let allocation: Allocation = serde_json::from_str(saved.allocation.as_deref()?).ok()?;
    let job_id = &saved.row.job_id;
    let handle = match state.nodes[node].ssh {
        None => ShellExecutor::find(run_id, job_id).await?, // its scope, or its exit file
        Some(_) => JobHandle::remote(0, run_id.to_string(), job_id.clone()), // the node finds it by the same ids
    };
    Some(Execution { node, allocation, handle: Some(handle) })
}

/// The job's last stored state over the fresh instance built from the spec
fn restore(job: &mut JobInstance, row: &JobRecord) {
    job.state      = JobState::from_str(&row.state).unwrap_or(JobState::Pending);
    job.exit_code  = row.exit_code.map(|code| code as i32);
    job.started_at = row.started_at.as_deref().and_then(parse_time);
    job.ended_at   = row.ended_at.as_deref().and_then(parse_time);
    job.log_path   = row.log_path.as_ref().map(PathBuf::from);
    job.reason     = row.reason.clone();
}

fn parse_time(text: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(text).ok().map(|time| time.with_timezone(&Utc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::{client, protocol::{Request, Response}, server};
    use crate::resource::discovery::SystemResources;
    use crate::store::RunStore;

    #[tokio::test]
    async fn cancel_survives_restart_before_the_next_tick() {
        let path = std::env::temp_dir().join(format!("roster-cancel-{}.db", uuid::Uuid::new_v4()));
        let resources = SystemResources { cpu_cores: 1, memory_mb: 64, gpus: vec![] };
        let store = RunStore::open(&path).await.unwrap();
        let (state, _) = DaemonState::new(resources.clone(), vec![], vec![], store);
        let spec = crate::workflow::spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n  - id: eval\n    command: 'true'\n    depends_on: [train]\n").unwrap();
        let id = uuid::Uuid::new_v4().to_string();
        let mut run = WorkflowRun::new(id.clone(), 0, spec, 0);
        run.jobs.get_mut("train").unwrap().state = JobState::Queued;
        state.store.upsert_run(&run).await.unwrap();
        state.runs.lock().await.insert(id.clone(), run);

        let (socket, peer) = tokio::net::UnixStream::pair().unwrap();
        let (reply, ()) = tokio::join!(
            client::exchange(socket, Request::Cancel { run_id: "1".into() }),
            server::handle_connection(peer, state.clone()),
        );
        assert!(matches!(reply.unwrap(), Response::Error { message } if message.contains("UUID")));
        assert!(state.store.cancellation_time(&id).await.unwrap().is_none());

        let (socket, peer) = tokio::net::UnixStream::pair().unwrap();
        let (reply, ()) = tokio::join!(
            client::exchange(socket, Request::Cancel { run_id: id.clone() }),
            server::handle_connection(peer, state.clone()),
        );
        assert!(matches!(reply.unwrap(), Response::Cancelled { waiting: 2, .. }));
        drop(state);

        let store = RunStore::open(&path).await.unwrap();
        let (state, _) = DaemonState::new(resources, vec![], vec![], store);
        take_back_runs(&state).await.unwrap();
        let runs = state.runs.lock().await;
        let jobs = &runs[&id].jobs;
        assert_eq!(jobs["train"].state, JobState::Queued);
        assert_eq!(jobs["eval"].state, JobState::Pending);
        assert!(jobs["train"].cancelling && jobs["eval"].cancelling);
        std::fs::remove_file(path).unwrap();
    }
}
