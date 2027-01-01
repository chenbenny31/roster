use std::collections::HashMap;
use std::path::Path;
use chrono::Utc;
use sqlx::sqlite::{SqliteConnectOptions, SqliteRow};
use sqlx::{Row, SqliteConnection, SqlitePool};

use crate::resource::pool::{Allocation, Holder};
use crate::workflow::model::{derive_run_state, JobInstance, JobState, WorkflowRun};

/// A run whose jobs hadn't all ended when the daemon stopped
pub struct SavedRun {
    pub run_id:       String,
    pub created_at:   String,
    pub spec_json:    Option<String>, // None for a run stored before specs were kept
    pub cancelled_at: Option<String>, // request time, even if jobs are still running
    pub jobs:         Vec<SavedJob>,
}

/// A job's last stored state, and where it ran
pub struct SavedJob {
    pub row:        JobRecord,
    pub node:       Option<String>, // node name while Running
    pub allocation: Option<String>, // JSON of what it held there
}

/// Persistent store for run and job state
/// SQLite is the CLI read source, in-memory DaemonState is scheduler's working set
pub struct RunStore {
    pool: SqlitePool,
}

/// One job in the run overview. Keep the stored state for display.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct JobSummary {
    pub position: Option<usize>, // one-based, only when declared in the saved workflow
    pub job_id:   String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_uuid: Option<String>,
    pub state:    String,
    #[serde(default)]
    pub execution_recorded: bool, // A start or exit was recorded. Older replies omit this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_indices: Option<Vec<u32>>, // Some([]) for CPU-only, None if unknown or unassigned
}

/// A run read from SQLite. Its status is derived from the job states.
#[derive(Debug)]
pub struct RunRecord {
    pub seq_id:        i64, // SQLite rowid for read-only shortcuts. May be reused.
    pub run_id:        String,
    pub workflow_name: String,
    pub status:        String,
    pub created_at:    String,
    pub cancel_requested_at: Option<String>, // First saved request, even while a job is running.
    pub jobs:          Vec<JobSummary>,
}

impl RunRecord {
    /// Use the same positions as read_log_ids, even when a job row is missing.
    fn order_jobs(&mut self, row: &SqliteRow) {
        let Ok(Some(saved)) = row.try_get::<Option<&str>, _>("spec_json") else {
            return;
        };
        let Ok(spec) = serde_json::from_str::<crate::workflow::spec::WorkflowSpec>(saved) else {
            tracing::warn!(run_id = %self.run_id, "unreadable job order");
            return;
        };
        let mut positions = HashMap::with_capacity(spec.jobs.len());
        for (i, job) in spec.jobs.iter().enumerate() {
            if positions.insert(job.id.as_str(), i + 1).is_some() {
                tracing::warn!(run_id = %self.run_id, "duplicate job in saved spec");
                return;
            }
        }
        for job in &mut self.jobs {
            job.position = positions.get(job.job_id.as_str()).copied();
        }
        self.jobs.sort_by_key(|job| (job.position.is_none(), job.position));
    }
}

/// A job's state, timestamps and outcome read from SQLite.
#[derive(Debug)]
pub struct JobRecord {
    pub run_id:     String,
    pub job_id:     String,
    pub state:      String,
    pub exit_code:  Option<i64>,
    pub started_at: Option<String>,
    pub ended_at:   Option<String>,
    pub log_path:   Option<String>,
    pub reason:     Option<String>,
}

impl RunStore {
    /// Open or create SQLite database and apply schema migrations
    pub async fn open(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true);

        let pool = SqlitePool::connect_with(options).await?;

        // schema migrations, idempotent, safe to run on every startup
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS runs (
                run_id        TEXT PRIMARY KEY NOT NULL,
                workflow_name TEXT NOT NULL,
                created_at    TEXT NOT NULL
            )",
        )
        .execute(&pool)
        .await?;

        sqlx::query(
            "CREATE TABLE IF NOT EXISTS jobs (
                run_id     TEXT NOT NULL,
                job_id     TEXT NOT NULL,
                state      TEXT NOT NULL,
                exit_code  INTEGER,
                started_at TEXT,
                ended_at   TEXT,
                log_path   TEXT,
                PRIMARY KEY (run_id, job_id)
            )",
        )
        .execute(&pool)
        .await?;

        // a controller's job or card test on this machine and what it holds, until it ends here
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS holds (
                run_id     TEXT NOT NULL,
                job_id     TEXT NOT NULL,
                allocation TEXT NOT NULL,
                PRIMARY KEY (run_id, job_id)
            )",
        )
        .execute(&pool)
        .await?;

        // Existing runs start with NULL in the new cancellation column.
        for (table, column) in [
            ("runs", "spec_json"), ("runs", "cancelled_at"),
            ("jobs", "node"), ("jobs", "allocation"), ("jobs", "reason"), ("jobs", "job_uuid"),
        ] {
            add_column(&pool, table, column).await?;
        }

        sqlx::query("CREATE UNIQUE INDEX IF NOT EXISTS jobs_by_uuid ON jobs(job_uuid)")
            .execute(&pool).await?;

        // Older databases have no UUIDs. Assign them once, before serving requests.
        let mut tx = pool.begin().await?;
        let missing = sqlx::query_scalar::<_, i64>("SELECT rowid FROM jobs WHERE job_uuid IS NULL")
            .fetch_all(&mut *tx).await?;
        for rowid in missing {
            sqlx::query("UPDATE jobs SET job_uuid = ? WHERE rowid = ? AND job_uuid IS NULL")
                .bind(uuid::Uuid::new_v4().to_string())
                .bind(rowid)
                .execute(&mut *tx).await?;
        }
        tx.commit().await?;

        Ok(Self { pool })
    }

    /// Save a new submission and its jobs atomically. Reject duplicate IDs to preserve prior decisions.
    /// Return the run's SeqID only after the transaction commits.
    pub async fn upsert_run(&self, run: &WorkflowRun) -> anyhow::Result<i64> {
        let mut tx = self.pool.begin().await?;
        let inserted = sqlx::query(
            "INSERT INTO runs (run_id, workflow_name, created_at, spec_json)
             VALUES (?, ?, ?, ?)",
        )
        .bind(&run.run_id)
        .bind(&run.workflow_name)
        .bind(run.created_at.to_rfc3339())
        .bind(serde_json::to_string(&run.spec)?)
        .execute(&mut *tx)
        .await?;
        anyhow::ensure!(inserted.rows_affected() == 1, "run {} was not saved", run.run_id);

        for job in run.jobs.values() {
            let job_uuid = uuid::Uuid::new_v4().to_string();
            Self::write_job(&mut tx, &run.run_id, job, None, Some(job_uuid)).await?;
        }
        tx.commit().await?;
        Ok(inserted.last_insert_rowid())
    }

    /// Commit an active run's first cancellation request before stopping jobs or replying.
    pub async fn record_cancel(&self, run_id: &str) -> anyhow::Result<()> {
        let mut tx = self.pool.begin().await?;
        let result = sqlx::query(
            "UPDATE runs SET cancelled_at = COALESCE(cancelled_at, ?) WHERE run_id = ?",
        )
        .bind(Utc::now().to_rfc3339())
        .bind(run_id)
        .execute(&mut *tx)
        .await?;
        anyhow::ensure!(result.rows_affected() == 1, "run '{}' not found", run_id);
        tx.commit().await?;
        Ok(())
    }

    /// Look up a previous request even after the run has left the controller's active set.
    pub async fn cancellation_time(&self, run_id: &str) -> anyhow::Result<Option<String>> {
        Ok(sqlx::query_scalar(
            "SELECT cancelled_at FROM runs WHERE run_id = ? AND cancelled_at IS NOT NULL",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?)
    }

    /// A terminal update keeps the last placement for status. Only Running jobs can reclaim it.
    pub async fn upsert_job(&self, run_id: &str, job: &JobInstance, node: Option<&str>) -> anyhow::Result<()> {
        let mut conn = self.pool.acquire().await?;
        Self::write_job(&mut conn, run_id, job, node, None).await
    }

    async fn write_job(conn: &mut SqliteConnection, run_id: &str, job: &JobInstance,
                       node: Option<&str>, new_uuid: Option<String>) -> anyhow::Result<()> {
        let allocation = match job.executions.first() {
            Some(execution) => Some(serde_json::to_string(&execution.allocation)?),
            None => None,
        };
        // A short job may finish before its Running write succeeds.
        let keep_placement = job.state.is_terminal() && (node.is_none() || allocation.is_none());
        let result = sqlx::query(
            "INSERT INTO jobs
             (run_id, job_id, state, exit_code, started_at, ended_at, log_path, node, allocation, reason, job_uuid)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(run_id, job_id) DO UPDATE SET
                 state = excluded.state, exit_code = excluded.exit_code,
                 started_at = excluded.started_at, ended_at = excluded.ended_at,
                 log_path = excluded.log_path, reason = excluded.reason,
                 node = CASE WHEN ?12 THEN jobs.node ELSE excluded.node END,
                 allocation = CASE WHEN ?12 THEN jobs.allocation ELSE excluded.allocation END",
        )
        .bind(run_id)
        .bind(&job.job_id)
        .bind(job.state.as_str())
        .bind(job.exit_code.map(|c| c as i64))
        .bind(job.started_at.as_ref().map(|t| t.to_rfc3339()))
        .bind(job.ended_at.as_ref().map(|t| t.to_rfc3339()))
        .bind(job.log_path.as_ref().map(|p| p.to_string_lossy().into_owned()))
        .bind(node)
        .bind(allocation)
        .bind(&job.reason)
        .bind(new_uuid) // Only the initial insert assigns a UUID. State updates preserve it.
        .bind(keep_placement) // ?12 keeps the node and allocation together
        .execute(conn)
        .await?;
        anyhow::ensure!(result.rows_affected() == 1, "job {run_id}/{} was not saved", job.job_id);
        Ok(())
    }

    /// Keep what a controller's job holds on this machine, so a restarted daemon books it again
    pub async fn save_hold(&self, holder: &Holder, allocation: &Allocation) -> anyhow::Result<()> {
        sqlx::query("INSERT OR REPLACE INTO holds (run_id, job_id, allocation) VALUES (?, ?, ?)")
            .bind(&holder.run_id)
            .bind(&holder.job_id)
            .bind(serde_json::to_string(allocation)?)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub async fn drop_hold(&self, holder: &Holder) -> anyhow::Result<()> {
        sqlx::query("DELETE FROM holds WHERE run_id = ? AND job_id = ?")
            .bind(&holder.run_id)
            .bind(&holder.job_id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    /// What controllers' jobs held here when the daemon stopped; a row that no longer parses is skipped
    pub async fn holds(&self) -> anyhow::Result<Vec<(Holder, Allocation)>> {
        let rows = sqlx::query("SELECT run_id, job_id, allocation FROM holds")
            .fetch_all(&self.pool)
            .await?;
        Ok(rows.into_iter().filter_map(|row| {
            let allocation = serde_json::from_str(row.get::<&str, _>("allocation")).ok()?;
            Some((Holder::new(row.get("run_id"), row.get("job_id")), allocation))
        }).collect())
    }

    /// A job that can't be taken back after a restart ends as Interrupted
    pub async fn interrupt(&self, run_id: &str, job_id: &str) -> anyhow::Result<()> {
        sqlx::query(
            "UPDATE jobs SET state = 'Interrupted', ended_at = ?
             WHERE run_id = ? AND job_id = ?",
        )
        .bind(Utc::now().to_rfc3339())
        .bind(run_id)
        .bind(job_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Runs with a job that hasn't ended, for the controller to take back after a restart
    pub async fn unfinished_runs(&self) -> anyhow::Result<Vec<SavedRun>> {
        let runs = sqlx::query(
            "SELECT run_id, created_at, spec_json, cancelled_at FROM runs r
             WHERE EXISTS (SELECT 1 FROM jobs j WHERE j.run_id = r.run_id
                           AND j.state IN ('Pending', 'Queued', 'Running'))
             ORDER BY created_at",
        )
        .fetch_all(&self.pool)
        .await?;

        let mut saved = Vec::new();
        for run in runs {
            let run_id: String = run.get("run_id");
            let jobs = sqlx::query(
                "SELECT run_id, job_id, state, exit_code, started_at, ended_at, log_path, reason,
                        CASE WHEN state = 'Running' THEN node END AS node,
                        CASE WHEN state = 'Running' THEN allocation END AS allocation
                 FROM jobs WHERE run_id = ?",
            )
            .bind(&run_id)
            .fetch_all(&self.pool)
            .await?;
            saved.push(SavedRun {
                run_id,
                created_at:   run.get("created_at"),
                spec_json:    run.get("spec_json"),
                cancelled_at: run.try_get("cancelled_at")?,
                jobs: jobs.into_iter().map(|row| SavedJob {
                    node:       row.get("node"),
                    allocation: row.get("allocation"),
                    row: JobRecord {
                        run_id:     row.get("run_id"),
                        job_id:     row.get("job_id"),
                        state:      row.get("state"),
                        exit_code:  row.get("exit_code"),
                        started_at: row.get("started_at"),
                        ended_at:   row.get("ended_at"),
                        log_path:   row.get("log_path"),
                        reason:     row.get("reason"),
                    },
                }).collect(),
            });
        }
        Ok(saved)
    }

    /// Read runs and jobs in one snapshot, then release the read lock before parsing specs.
    pub async fn list_runs(&self) -> anyhow::Result<Vec<RunRecord>> {
        let mut tx = self.pool.begin().await?;
        let runs = sqlx::query(
            "SELECT rowid AS seq_id, run_id, workflow_name, created_at, spec_json, cancelled_at
             FROM runs ORDER BY created_at DESC, run_id",
        )
        .fetch_all(&mut *tx)
        .await?;
        let jobs = sqlx::query(
            "SELECT run_id, job_id, job_uuid, state AS job_state, node, allocation,
                    (started_at IS NOT NULL OR exit_code IS NOT NULL) AS execution_recorded
             FROM jobs ORDER BY run_id, job_id",
        )
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;

        let mut pending: Vec<_> = runs.iter().map(RunAccumulator::new).collect();
        let mut by_id: HashMap<&str, _> = runs.iter().zip(&mut pending)
            .map(|(row, run)| (row.get("run_id"), run)).collect();
        for job in jobs {
            if let Some(run) = by_id.get_mut(job.get::<&str, _>("run_id")) {
                run.push_job(&job);
            }
        }

        let mut result = Vec::with_capacity(runs.len());
        for (accumulator, row) in pending.into_iter().zip(runs) {
            let mut run = accumulator.into_run_record(row.try_get("cancelled_at")?);
            run.order_jobs(&row);
            result.push(run);
        }
        Ok(result)
    }

    /// Expand a read-only shortcut before looking up jobs. Mutations require the original UUID.
    pub(crate) async fn read_run_id(&self, target: String) -> anyhow::Result<String> {
        if !target.bytes().all(|b| b.is_ascii_digit()) {
            return Ok(target);
        }
        let Some(number) = target.parse::<i64>().ok().filter(|n| *n > 0) else {
            anyhow::bail!("invalid run number '{}'", target);
        };
        sqlx::query_scalar("SELECT run_id FROM runs WHERE rowid = ?")
            .bind(number)
            .fetch_optional(&self.pool)
            .await?
            .ok_or_else(|| anyhow::anyhow!("run '{}' not found", target))
    }

    /// A bare UUID must name exactly one run or one job with an existing parent.
    pub(crate) async fn read_uuid(&self, input: &str) -> anyhow::Result<(String, Option<String>)> {
        let id = uuid::Uuid::try_parse(input).ok()
            .filter(|_| input.len() == uuid::fmt::Hyphenated::LENGTH)
            .ok_or_else(|| anyhow::anyhow!("expected a full UUID"))?;
        let mut matches: Vec<(String, Option<String>)> = sqlx::query_as(
            "SELECT run_id, NULL FROM runs WHERE run_id = ?1
             UNION ALL
             SELECT j.run_id, j.job_id FROM jobs j JOIN runs r ON r.run_id = j.run_id
             WHERE j.job_uuid = ?1",
        )
        .bind(id.to_string())
        .fetch_all(&self.pool)
        .await?;

        match matches.len() {
            0 => anyhow::bail!("UUID '{id}' not found"),
            1 => Ok(matches.remove(0)),
            _ => anyhow::bail!("UUID '{id}' names both a run and a job"),
        }
    }

    /// Logs always require a job, even if the input is a valid run UUID.
    pub(crate) async fn read_job_uuid(&self, input: &str) -> anyhow::Result<(String, String)> {
        let (run, job) = self.read_uuid(input).await?;
        let job = job.ok_or_else(|| anyhow::anyhow!("job UUID '{input}' not found"))?;
        Ok((run, job))
    }

    /// Only NUMBER/NUMBER uses declaration order. UUID/JOB_ID always names the job literally.
    pub(crate) async fn read_log_ids(&self, run: String, job: String) -> anyhow::Result<(String, String)> {
        let by_position = run.bytes().all(|b| b.is_ascii_digit()) && job.bytes().all(|b| b.is_ascii_digit());
        let run_id = self.read_run_id(run).await?;
        if !by_position {
            return Ok((run_id, job));
        }

        let saved: Option<String> = sqlx::query_scalar("SELECT spec_json FROM runs WHERE run_id = ?")
            .bind(&run_id)
            .fetch_one(&self.pool)
            .await?;
        let Some(saved) = saved else {
            anyhow::bail!("no saved job order, use roster log {}/JOB_ID", run_id);
        };
        let spec: crate::workflow::spec::WorkflowSpec = serde_json::from_str(&saved)?;
        let selected = job.parse::<usize>().ok()
            .and_then(|n| n.checked_sub(1))
            .and_then(|index| spec.jobs.get(index))
            .ok_or_else(|| anyhow::anyhow!("job number '{}' not found in run '{}'", job, run_id))?;
        Ok((run_id, selected.id.clone()))
    }

    /// Get a single run by ID, return None if not found
    pub async fn get_run(&self, run_id: &str) -> anyhow::Result<Option<RunRecord>> {
        Ok(self.run_snapshot(run_id).await?.map(|(run, _)| run))
    }

    /// Derive the run state and the ordered job details from the same read transaction.
    pub(crate) async fn run_snapshot(&self, run_id: &str) -> anyhow::Result<Option<(RunRecord, Vec<JobRecord>)>> {
        let mut tx = self.pool.begin().await?;
        let rows = sqlx::query(
            "SELECT r.rowid AS seq_id, r.run_id, r.workflow_name, r.created_at, j.job_id, j.state AS job_state,
                    j.job_uuid, j.node, j.allocation, j.exit_code, j.started_at, j.ended_at, j.log_path, j.reason,
                    (j.started_at IS NOT NULL OR j.exit_code IS NOT NULL) AS execution_recorded
             FROM runs r
             LEFT JOIN jobs j on j.run_id = r.run_id
             WHERE r.run_id = ? ORDER BY j.job_id",
        )
        .bind(run_id)
        .fetch_all(&mut *tx)
        .await?;

        if rows.is_empty() {
            tx.commit().await?;
            return Ok(None);
        }

        let saved = sqlx::query("SELECT spec_json, cancelled_at FROM runs WHERE run_id = ?")
            .bind(run_id)
            .fetch_one(&mut *tx)
            .await?;
        tx.commit().await?;

        let mut accumulator = RunAccumulator::new(&rows[0]);
        let mut by_id = HashMap::with_capacity(rows.len());
        for row in &rows {
            accumulator.push_job(row);
            if let Some(id) = row.get::<Option<&str>, _>("job_id") {
                by_id.insert(id, row);
            }
        }

        let mut run = accumulator.into_run_record(saved.try_get("cancelled_at")?);
        run.order_jobs(&saved);
        let mut jobs = Vec::with_capacity(run.jobs.len());
        for job in &run.jobs {
            let row = by_id.get(job.job_id.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing detail for job '{}'", job.job_id))?;
            jobs.push(JobRecord::from_row(row)?);
        }
        Ok(Some((run, jobs)))
    }

    /// List all jobs for a run ordered by job_id
    pub async fn list_jobs(&self, run_id: &str) -> anyhow::Result<Vec<JobRecord>> {
        let rows = sqlx::query(
            "SELECT run_id, job_id, state AS job_state, exit_code, started_at, ended_at, log_path, reason
             FROM jobs WHERE run_id = ? ORDER BY job_id",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(JobRecord::from_row).collect()
    }
}

impl JobRecord {
    fn from_row(row: &SqliteRow) -> anyhow::Result<Self> {
        Ok(Self {
            run_id: row.try_get("run_id")?,
            job_id: row.try_get("job_id")?,
            state: row.try_get("job_state")?,
            exit_code: row.try_get("exit_code")?,
            started_at: row.try_get("started_at")?,
            ended_at: row.try_get("ended_at")?,
            log_path: row.try_get("log_path")?,
            reason: row.try_get("reason")?,
        })
    }
}

/// Add a TEXT column unless the table has it already; a database from an earlier release lacks it
async fn add_column(pool: &SqlitePool, table: &str, column: &str) -> anyhow::Result<()> {
    let present = sqlx::query(&format!("PRAGMA table_info({})", table))
        .fetch_all(pool)
        .await?
        .iter()
        .any(|row| row.get::<String, _>("name") == column);
    if !present {
        sqlx::query(&format!("ALTER TABLE {} ADD COLUMN {} TEXT", table, column)).execute(pool).await?;
    }
    Ok(())
}

/// Accumulates one run's identity plus its jobs' states
struct RunAccumulator {
    seq_id:         i64,
    run_id:         String,
    workflow_name:  String,
    created_at:     String,
    jobs:           Vec<JobSummary>,
}

impl RunAccumulator {
    fn new(row: &SqliteRow) -> Self {
        Self {
            seq_id: row.get("seq_id"),
            run_id: row.get("run_id"),
            workflow_name: row.get("workflow_name"),
            created_at: row.get("created_at"),
            jobs: Vec::new(),
        }
    }

    fn push_job(&mut self, row: &SqliteRow) {
        // A LEFT JOIN returns a null state for a run without jobs.
        if let Some(state) = row.get::<Option<String>, _>("job_state") {
            let placed = JobState::from_str(&state).is_some_and(|s| s == JobState::Running || s.is_terminal());
            let (node, gpu_indices) = if placed {
                let node = row.try_get::<Option<String>, _>("node").ok().flatten();
                let indices = row.try_get::<Option<&str>, _>("allocation").ok().flatten()
                    .and_then(|json| serde_json::from_str::<Allocation>(json).ok())
                    .map(|a| a.gpus.into_iter().map(|gpu| gpu.index).collect());
                (node, indices)
            } else {
                (None, None)
            };
            self.jobs.push(JobSummary {
                position: None, job_id: row.get("job_id"), state, node, gpu_indices,
                job_uuid: row.try_get("job_uuid").ok().flatten(),
                execution_recorded: row.get("execution_recorded"),
            });
        }
    }

    fn into_run_record(self, cancel_requested_at: Option<String>) -> RunRecord {
        let states = self.jobs.iter().map(|job| {
            JobState::from_str(&job.state).unwrap_or_else(|| {
                tracing::warn!(
                    run_id = %self.run_id,
                    job_id = %job.job_id,
                    state = %job.state,
                    "unparseable job state in SQL row, treating as Failed"
                );
                JobState::Failed
            })
        });
        let status = derive_run_state(states).as_str().to_string();
        RunRecord {
            seq_id:        self.seq_id,
            run_id:        self.run_id,
            workflow_name: self.workflow_name,
            status,
            created_at:    self.created_at,
            cancel_requested_at,
            jobs:          self.jobs,
        }
    }
}

// tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::pool::GpuAllocation;
    use crate::workflow::model::Execution;
    use crate::workflow::spec::{self, WorkflowSpec};

    #[tokio::test]
    async fn an_unfinished_run_keeps_its_spec_and_where_its_job_runs() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: python train.py\n  - id: done\n    command: 'true'\n").unwrap();
        let mut run = WorkflowRun::new("run-1".into(), 0, spec, 0);
        let seq_id = store.upsert_run(&run).await.unwrap();
        assert_eq!(store.get_run("run-1").await.unwrap().unwrap().seq_id, seq_id);
        assert_eq!(store.list_jobs("run-1").await.unwrap().len(), 2);

        let train = run.jobs.get_mut("train").unwrap();
        train.state = JobState::Running;
        let gpus = vec![GpuAllocation { index: 1, vram_mb: 24_000 }];
        train.executions = vec![Execution { node: 2, allocation: Allocation { cpu: 1, memory_mb: 512, gpus }, handle: None }];
        store.upsert_job("run-1", train, Some("sim-2")).await.unwrap();
        let done = run.jobs.get_mut("done").unwrap();
        done.state = JobState::Succeeded;
        store.upsert_job("run-1", done, None).await.unwrap();

        let runs = store.list_runs().await.unwrap();
        let detail = store.get_run("run-1").await.unwrap().unwrap();
        for row in [&runs[0], &detail] {
            assert_eq!(row.status, "Running");
            assert_eq!(row.jobs.len(), 2);
            let train = row.jobs.iter().find(|j| j.job_id == "train").unwrap();
            assert_eq!(train.state, "Running");
            assert_eq!(train.node.as_deref(), Some("sim-2"));
            assert_eq!(train.gpu_indices.as_deref(), Some(&[1][..]));
            assert!(row.jobs.iter().any(|j| j.job_id == "done" && j.state == "Succeeded"));
        }

        let saved = store.unfinished_runs().await.unwrap();
        assert_eq!(saved.len(), 1);
        let spec: WorkflowSpec = serde_json::from_str(saved[0].spec_json.as_deref().unwrap()).unwrap();
        assert_eq!(spec.jobs.len(), 2);
        let train = saved[0].jobs.iter().find(|job| job.row.job_id == "train").unwrap();
        assert_eq!(train.node.as_deref(), Some("sim-2"));
        let allocation: Allocation = serde_json::from_str(train.allocation.as_deref().unwrap()).unwrap();
        assert_eq!(allocation.gpus[0].index, 1);

        let cpu = Allocation { gpus: vec![], ..allocation };
        for (json, expected) in [(serde_json::to_string(&cpu).unwrap(), Some(vec![])), ("bad".into(), None)] {
            sqlx::query("UPDATE jobs SET allocation = ? WHERE run_id = 'run-1' AND job_id = 'train'")
                .bind(json).execute(&store.pool).await.unwrap();
            let row = store.get_run("run-1").await.unwrap().unwrap();
            assert_eq!(row.jobs[0].gpu_indices, expected);
        }

        sqlx::query("UPDATE jobs SET node = x'ff', allocation = x'ff' WHERE job_id = 'train'")
            .execute(&store.pool).await.unwrap();
        let row = store.get_run("run-1").await.unwrap().unwrap();
        assert!(row.jobs[0].node.is_none() && row.jobs[0].gpu_indices.is_none());

        store.interrupt("run-1", "train").await.unwrap();
        assert!(store.unfinished_runs().await.unwrap().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[tokio::test]
    async fn an_exit_saves_placement_when_the_running_write_failed() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n    resources: {gpu: 1}\n").unwrap();
        let mut run = WorkflowRun::new("r".into(), 0, spec, 0);
        store.upsert_run(&run).await.unwrap();
        let job = run.jobs.get_mut("train").unwrap();
        job.state = JobState::Queued;
        store.upsert_job("r", job, None).await.unwrap();

        sqlx::query("CREATE TRIGGER skip_running BEFORE UPDATE ON jobs
                     WHEN NEW.state = 'Running' BEGIN SELECT RAISE(IGNORE); END")
            .execute(&store.pool).await.unwrap();
        job.state = JobState::Running;
        job.started_at = Some(Utc::now());
        let gpus = vec![GpuAllocation { index: 1, vram_mb: 8192 }];
        let allocation = Allocation { cpu: 1, memory_mb: 512, gpus };
        job.executions.push(Execution { node: 0, allocation, handle: None });
        assert!(store.upsert_job("r", job, Some("gpu-a")).await.is_err());
        assert_eq!(store.list_jobs("r").await.unwrap()[0].state, "Queued");

        job.state = JobState::Succeeded;
        job.ended_at = Some(Utc::now());
        job.exit_code = Some(0);
        store.upsert_job("r", job, Some("gpu-a")).await.unwrap();
        let (run, jobs) = store.run_snapshot("r").await.unwrap().unwrap();
        assert_eq!(jobs[0].state, "Succeeded");
        assert_eq!(jobs[0].exit_code, Some(0));
        assert_eq!(run.jobs[0].node.as_deref(), Some("gpu-a"));
        assert_eq!(run.jobs[0].gpu_indices.as_deref(), Some(&[1][..]));
        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn finished_placement_is_visible_only_to_status() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n  - id: wait\n    command: 'true'\n").unwrap();
        let mut run = WorkflowRun::new("r".into(), 0, spec, 0);
        store.upsert_run(&run).await.unwrap();
        let job = run.jobs.get_mut("train").unwrap();
        job.state = JobState::Running;
        job.started_at = Some(Utc::now());
        let gpus = vec![GpuAllocation { index: 1, vram_mb: 8192 }];
        let allocation = Allocation { cpu: 1, memory_mb: 512, gpus };
        job.executions.push(Execution { node: 0, allocation, handle: None });
        store.upsert_job("r", job, Some("gpu-a")).await.unwrap();

        job.executions.clear();
        job.state = JobState::Cancelled;
        store.upsert_job("r", job, None).await.unwrap();
        store.pool.close().await;
        let store = RunStore::open(&path).await.unwrap();
        let detail = store.get_run("r").await.unwrap().unwrap();
        for run in [&detail, &store.list_runs().await.unwrap()[0]] {
            assert_eq!(run.jobs[0].node.as_deref(), Some("gpu-a"));
            assert_eq!(run.jobs[0].gpu_indices.as_deref(), Some(&[1][..]));
            assert!(run.jobs[1].node.is_none() && run.jobs[1].gpu_indices.is_none());
        }
        let saved = store.unfinished_runs().await.unwrap();
        assert!(saved[0].jobs.iter().all(|j| j.node.is_none() && j.allocation.is_none()));
        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn an_unknown_job_state_is_preserved_even_when_the_run_fails() {
        let row = RunAccumulator {
            seq_id: 1,
            run_id: "run-1".into(),
            workflow_name: "test".into(),
            created_at: "2026-01-01".into(),
            jobs: vec![JobSummary {
                position: None, job_id: "train".into(), job_uuid: None, state: "Unrecognized".into(),
                node: None, gpu_indices: None, execution_recorded: false,
            }],
        }.into_run_record(None);
        assert_eq!(row.status, "Failed");
        assert_eq!(row.jobs[0].state, "Unrecognized");
    }

    #[tokio::test]
    async fn list_and_detail_use_the_run_rowid_instead_of_list_position() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        sqlx::query(
            "INSERT INTO runs (rowid, run_id, workflow_name, created_at) VALUES
             (42, 'old', 'train', '2026-01-01'), (7, 'new', 'probe', '2026-01-02')",
        )
        .execute(&store.pool).await.unwrap();

        let runs = store.list_runs().await.unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!((runs[0].seq_id, runs[1].seq_id), (7, 42));
        assert!(runs.iter().all(|run| run.jobs.is_empty()));
        assert_eq!(store.read_run_id("42".into()).await.unwrap(), "old");
        assert!(store.read_log_ids("42".into(), "1".into()).await.is_err());
        assert_eq!(store.read_run_id("new".into()).await.unwrap(), "new");
        for invalid in ["0", "8", "9223372036854775808"] {
            assert!(store.read_run_id(invalid.into()).await.is_err());
        }
        for run in runs {
            let detail = store.get_run(&run.run_id).await.unwrap().unwrap();
            assert_eq!(detail.seq_id, run.seq_id);
        }
        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn numbered_logs_follow_yaml_order_and_uuid_logs_keep_numeric_names() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: z\n    command: 'true'\n  - id: '1'\n    command: 'true'\n").unwrap();
        let id = uuid::Uuid::new_v4().to_string();
        store.upsert_run(&WorkflowRun::new(id.clone(), 0, spec, 0)).await.unwrap();

        sqlx::query("UPDATE jobs SET state = 'Failed', exit_code = 11 WHERE job_id = 'z'")
            .execute(&store.pool).await.unwrap();
        let (detail, jobs) = store.run_snapshot(&id).await.unwrap().unwrap();
        assert_eq!(detail.status, "Failed");
        assert_eq!(jobs[0].job_id, "z");
        assert_eq!(jobs[0].state, detail.jobs[0].state);
        assert_eq!(jobs[0].exit_code, Some(11));
        assert_eq!(jobs[1].job_id, "1");
        assert_eq!(jobs[1].exit_code, None);
        let positions = |row: &RunRecord| row.jobs.iter()
            .map(|j| (j.job_id.clone(), j.position)).collect::<Vec<_>>();
        assert_eq!(positions(&detail), [("z".into(), Some(1)), ("1".into(), Some(2))]);
        let runs = store.list_runs().await.unwrap();
        assert_eq!(positions(&runs[0]), positions(&detail));
        for run in [&runs[0], &detail] {
            assert!(run.jobs[0].execution_recorded);
            assert!(!run.jobs[1].execution_recorded);
        }

        for (run, job, expected) in [("1", "1", "z"), ("1", "2", "1"), ("1", "z", "z"), (id.as_str(), "1", "1")] {
            let ids = store.read_log_ids(run.into(), job.into()).await.unwrap();
            assert_eq!(ids, (id.clone(), expected.into()));
        }
        for invalid in ["0", "3", "18446744073709551616"] {
            assert!(store.read_log_ids("1".into(), invalid.into()).await.is_err());
        }

        sqlx::query("UPDATE jobs SET job_id = 'extra' WHERE job_id = 'z'")
            .execute(&store.pool).await.unwrap();
        let gap = store.get_run(&id).await.unwrap().unwrap();
        assert_eq!(positions(&gap), [("1".into(), Some(2)), ("extra".into(), None)]);
        assert_eq!(positions(&store.list_runs().await.unwrap()[0]), positions(&gap));

        let duplicate = r#"{"name":"t","jobs":[{"id":"1","command":"a"},{"id":"1","command":"b"}]}"#;
        for saved in [None, Some("bad json"), Some(duplicate)] {
            sqlx::query("UPDATE runs SET spec_json = ?").bind(saved)
                .execute(&store.pool).await.unwrap();
            let row = store.get_run(&id).await.unwrap().unwrap();
            assert_eq!(row.jobs.len(), 2);
            assert!(row.jobs.iter().all(|job| job.position.is_none()));
            assert_eq!(positions(&store.list_runs().await.unwrap()[0]), positions(&row));
        }
        let spec = spec::parse("name: t\njobs:\n  - id: '1'\n    command: 'true'\n").unwrap();
        store.upsert_run(&WorkflowRun::new("other".into(), 0, spec, 0)).await.unwrap();
        let runs = store.list_runs().await.unwrap();
        let other = runs.iter().find(|run| run.run_id == "other").unwrap();
        assert_eq!(positions(other), [("1".into(), Some(1))]);
        let original = runs.iter().find(|run| run.run_id == id).unwrap();
        assert!(original.jobs.iter().all(|job| job.position.is_none()));

        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn a_failed_second_job_rolls_back_the_entire_submission() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        sqlx::query(
            "CREATE TRIGGER fail_second BEFORE INSERT ON jobs
             WHEN EXISTS (SELECT 1 FROM jobs WHERE run_id = NEW.run_id)
             BEGIN SELECT RAISE(ABORT, 'second job rejected'); END",
        )
        .execute(&store.pool)
        .await.unwrap();

        let spec = spec::parse("name: t\njobs:\n  - id: a\n    command: 'true'\n  - id: b\n    command: 'true'\n").unwrap();
        let run = WorkflowRun::new("run-1".into(), 0, spec, 0);
        let error = store.upsert_run(&run).await.unwrap_err();
        assert!(error.to_string().contains("second job rejected"));
        assert!(store.get_run("run-1").await.unwrap().is_none());
        assert!(store.list_jobs("run-1").await.unwrap().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[tokio::test]
    async fn a_skipped_insert_rolls_back_the_entire_submission() {
        let spec = spec::parse("name: t\njobs:\n  - id: a\n    command: 'true'\n  - id: b\n    command: 'true'\n").unwrap();
        let run = WorkflowRun::new("run-1".into(), 0, spec, 0);

        for trigger in [
            "CREATE TRIGGER skip BEFORE INSERT ON runs BEGIN SELECT RAISE(IGNORE); END",
            "CREATE TRIGGER skip BEFORE INSERT ON jobs
             WHEN EXISTS (SELECT 1 FROM jobs WHERE run_id = NEW.run_id)
             BEGIN SELECT RAISE(IGNORE); END",
        ] {
            let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
            let store = RunStore::open(&path).await.unwrap();
            sqlx::query(trigger).execute(&store.pool).await.unwrap();
            assert!(store.upsert_run(&run).await.is_err(), "{trigger}");
            assert!(store.get_run("run-1").await.unwrap().is_none());
            assert!(store.list_jobs("run-1").await.unwrap().is_empty());
            sqlx::query("DROP TRIGGER skip").execute(&store.pool).await.unwrap();
            store.upsert_run(&run).await.unwrap();
            assert_eq!(store.list_jobs("run-1").await.unwrap().len(), 2);
            store.pool.close().await;
            std::fs::remove_file(path).unwrap();
        }
    }

    #[tokio::test]
    async fn job_uuids_survive_state_changes_and_restart() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: a\n    command: 'true'\n  - id: b\n    command: 'true'\n").unwrap();
        let mut run = WorkflowRun::new("r".into(), 0, spec, 0);
        store.upsert_run(&run).await.unwrap();
        let ids = "SELECT job_uuid FROM jobs ORDER BY job_id";
        let before: Vec<String> = sqlx::query_scalar(ids).fetch_all(&store.pool).await.unwrap();
        assert_eq!(before.len(), 2);
        assert_ne!(before[0], before[1]);
        for id in &before {
            assert_eq!(uuid::Uuid::parse_str(id).unwrap().get_version_num(), 4);
        }

        let job = run.jobs.get_mut("a").unwrap();
        job.state = JobState::Cancelled;
        store.upsert_job("r", job, None).await.unwrap();
        store.pool.close().await;
        let store = RunStore::open(&path).await.unwrap();
        let after: Vec<String> = sqlx::query_scalar(ids).fetch_all(&store.pool).await.unwrap();
        assert_eq!(after, before);
        let id = &after[0];
        assert_eq!(store.read_uuid(id).await.unwrap(), ("r".into(), Some("a".into())));
        assert_eq!(store.read_job_uuid(&id.to_ascii_uppercase()).await.unwrap(), ("r".into(), "a".into()));
        assert!(store.read_job_uuid(&id[..8]).await.is_err());
        assert!(store.read_job_uuid(&id.replace('-', "")).await.is_err());
        assert!(store.read_job_uuid(&uuid::Uuid::nil().to_string()).await.is_err());

        sqlx::query("INSERT INTO runs (run_id, workflow_name, created_at) VALUES (?, 'other', '2026-12-31')")
            .bind(id).execute(&store.pool).await.unwrap();
        assert!(store.read_job_uuid(id).await.unwrap_err().to_string().contains("both a run and a job"));
        sqlx::query("DELETE FROM jobs WHERE job_uuid = ?").bind(id).execute(&store.pool).await.unwrap();
        assert_eq!(store.read_uuid(&id.to_ascii_uppercase()).await.unwrap(), (id.clone(), None));
        assert!(store.read_job_uuid(id).await.is_err());
        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn reopening_assigns_only_missing_job_uuids() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let existing = uuid::Uuid::new_v4().to_string();
        sqlx::query("INSERT INTO jobs (run_id, job_id, state, job_uuid) VALUES
                     ('old', 'train', 'Succeeded', NULL), ('new', 'train', 'Running', ?)")
            .bind(&existing).execute(&store.pool).await.unwrap();
        store.pool.close().await;

        let ids = "SELECT job_uuid FROM jobs ORDER BY run_id";
        let store = RunStore::open(&path).await.unwrap();
        let first: Vec<String> = sqlx::query_scalar(ids).fetch_all(&store.pool).await.unwrap();
        assert_eq!(first[0], existing);
        assert_eq!(uuid::Uuid::parse_str(&first[1]).unwrap().get_version_num(), 4);
        store.pool.close().await;

        let store = RunStore::open(&path).await.unwrap();
        let second: Vec<String> = sqlx::query_scalar(ids).fetch_all(&store.pool).await.unwrap();
        assert_eq!(second, first);
        store.pool.close().await;
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn a_cancel_request_survives_restart_and_retries() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: train\n    command: 'true'\n").unwrap();
        let mut run = WorkflowRun::new("r".into(), 0, spec, 0);
        store.upsert_run(&run).await.unwrap();
        assert!(store.cancellation_time("r").await.unwrap().is_none());
        assert!(store.get_run("r").await.unwrap().unwrap().cancel_requested_at.is_none());
        assert!(store.record_cancel("missing").await.is_err());

        store.record_cancel("r").await.unwrap();
        let first = store.cancellation_time("r").await.unwrap().unwrap();
        store.pool.close().await;

        let store = RunStore::open(&path).await.unwrap();
        let saved = store.unfinished_runs().await.unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].cancelled_at.as_ref(), Some(&first));
        assert_eq!(saved[0].jobs[0].row.state, "Pending");
        let (detail, jobs) = store.run_snapshot("r").await.unwrap().unwrap();
        assert_eq!(detail.cancel_requested_at.as_ref(), Some(&first));
        assert_eq!(detail.status, "Pending");
        assert_eq!(jobs[0].state, "Pending");

        store.record_cancel("r").await.unwrap();
        assert!(store.upsert_run(&run).await.is_err());
        let job = run.jobs.get_mut("train").unwrap();
        job.state = JobState::Cancelled;
        store.upsert_job("r", job, None).await.unwrap();
        assert!(store.unfinished_runs().await.unwrap().is_empty());
        let runs = store.list_runs().await.unwrap();
        assert_eq!(runs[0].cancel_requested_at.as_ref(), Some(&first));
        assert_eq!(runs[0].status, "Cancelled");
        assert_eq!(store.cancellation_time("r").await.unwrap(), Some(first));
        store.pool.close().await;
        std::fs::remove_file(&path).unwrap();
    }

    #[tokio::test]
    async fn a_hold_is_kept_until_dropped() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let holder = Holder::new("run-1", "train");
        let allocation = Allocation { cpu: 1, memory_mb: 512, gpus: vec![GpuAllocation { index: 3, vram_mb: 8_192 }] };
        store.save_hold(&holder, &allocation).await.unwrap();
        store.save_hold(&holder, &allocation).await.unwrap(); // the same launch again
        let holds = store.holds().await.unwrap();
        assert_eq!(holds.len(), 1);
        assert_eq!((&holds[0].0, holds[0].1.gpus[0].index), (&holder, 3));
        store.drop_hold(&holder).await.unwrap();
        assert!(store.holds().await.unwrap().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[tokio::test]
    async fn a_job_that_failed_without_running_keeps_why() {
        let path = std::env::temp_dir().join(format!("roster-store-{}.db", uuid::Uuid::new_v4()));
        let store = RunStore::open(&path).await.unwrap();
        let spec = spec::parse("name: t\njobs:\n  - id: typo\n    command: pythn train.py\n").unwrap();
        let mut run = WorkflowRun::new("run-1".into(), 0, spec, 0);
        store.upsert_run(&run).await.unwrap();

        let typo = run.jobs.get_mut("typo").unwrap();
        typo.state  = JobState::Failed;
        typo.reason = Some("turned down by local: 'pythn' not found on PATH /usr/bin".into());
        store.upsert_job("run-1", typo, None).await.unwrap();

        let jobs = store.list_jobs("run-1").await.unwrap();
        assert_eq!(jobs[0].reason.as_deref(), Some("turned down by local: 'pythn' not found on PATH /usr/bin"));
        std::fs::remove_file(&path).ok();
    }
}
