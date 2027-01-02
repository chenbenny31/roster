//! Wire protocol for roster IPC
//!
//! Format: one JSON object per line, \n-terminated
//! Max message size: 1MB, enforced by server
//! One request -> one response -> close, except for subscribe

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::resource::discovery::SystemResources;
use crate::resource::health::GpuHealth;
use crate::resource::pool::{Allocation, Holder};
use crate::resource::qualify::TestResult;
use crate::store::JobSummary;
use crate::workflow::spec::JobSpec;

/// Only the full, hyphenated run UUID is valid for cancellation.
pub fn parse_cancel_id(input: &str) -> Result<String, &'static str> {
    const INVALID: &str = "cancellation requires the full run UUID shown by 'roster status'";
    if input.len() != uuid::fmt::Hyphenated::LENGTH {
        return Err(INVALID);
    }
    uuid::Uuid::try_parse(input).map(|id| id.to_string()).map_err(|_| INVALID)
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type")]
pub enum Request {
    Ping,
    Submit { spec_yaml: String }, // client read file and send content
    Ps,
    Status {
        run_id: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_job: bool, // only a bare UUID can name either a run or a job
    },
    Logs { run_id: String, job_id: String },
    LogByUuid { job_uuid: String },
    Follow { id: String, offset: u64 }, // controller resolves the same selectors as log
    Cancel { run_id: String },
    Info, // this machine's daemon, for `roster info`/`stop`/`node add` and the tunnel health check
    Nodes, // the nodes this daemon places jobs on, for `roster node ls` and `roster info NODE`
    ClearGpu { node: Option<String>, gpu: u32 }, // `roster gpu clear`; a named node gets it with node None
    GpuQualified { index: u32, result: TestResult }, // from `roster qualify` to its own daemon
    Subscribe, // the connection becomes a stream of Snapshot, Events and Heartbeat until either side closes it

    // worker operations, sent by a controller through the node's tunnel
    // an execution is named by (run_id, job_id); one per job for now
    Launch { run_id: String, job: JobSpec, allocation: Allocation },
    Poll   { run_id: String, job_id: String },
    Kill   { run_id: String, job_id: String },
    ReadLog { run_id: String, job_id: String, offset: u64 }, // one bounded read on the worker
    LogTail { run_id: String, job_id: String, bytes: u64 }, // the end of a job's log, for `roster logs` and failure reasons
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type")]
pub enum Response {
    Pong,
    Stopping { pid: u32 }, // A Launch receiving this reply was refused before execution.
    Submitted { run_id: String, seq_id: Option<i64> },
    PsResult { runs: Vec<RunSummary>},
    StatusResult { run: RunDetail },
    Log { text: String }, // the end of a job's log, read on the node that ran it
    LogChunk { data: Vec<u8>, done: bool }, // only the controller can confirm the end
    Cancelled { run_id: String, stopped: usize, waiting: usize, errors: Vec<String> }, // running jobs stopped, jobs that hadn't started, stops that failed
    Error { message: String },
    Info(NodeInfo),
    Nodes { nodes: Vec<NodeStatus> },
    GpuCleared,
    Recorded,
    Snapshot  { jobs: Vec<JobUpdate>, info: NodeInfo }, // first on a Subscribe stream, and again after it fell a lap behind
    Events    { jobs: Vec<JobUpdate> },                 // the jobs that changed in the last 10 ms
    Heartbeat { info: NodeInfo },                       // every second: still here, with this machine's GPU readings

    Launched { host_pid: u32 },
    Rejected { reason: String },         // the node won't run this job; the controller tries another node
    Busy     { reason: String },         // a card asked for is held here by another job; the job may come back later
    Polled   { exit_code: Option<i32> }, // None while running
    Killed,
}

/// What a machine's daemon reports about itself, printed by `roster info`
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct NodeInfo {
    pub version:      String, // crate version, controller and node must match
    pub pid:          u32,    // `roster stop` signals it
    pub socket:       String, // absolute path of the daemon's socket
    pub running_jobs: usize,  // as controller or worker; `roster stop` refuses while nonzero unless they survive it
    #[serde(default)]
    pub jobs_survive_restart: bool, // jobs run in systemd scopes, and this daemon takes them back when it starts
    pub resources:    SystemResources,
    #[serde(default)]
    pub gpu_health:   Vec<GpuHealth>, // live readings, empty without NVML
}

/// A job's state as the streaming daemon sees it, whichever daemon placed it; the one that placed it decides its
/// final state and knows it by run_id
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct JobUpdate {
    pub run_id: String,
    pub job_id: String,
    pub state:  String, // JobState::as_str
}

/// One node as this daemon sees it, printed by `roster node ls` and `roster info NODE`
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct NodeStatus {
    pub name:           String,
    pub ssh:            Option<String>, // None = this machine
    pub online:         bool,
    pub state:          String,         // node::NodeState as text, e.g. "ssh tunnel down: ..."
    pub since:          DateTime<Utc>,  // when the node entered that state
    pub running_jobs:   usize,          // jobs placed there; held while the node is offline
    pub total:          SystemResources,
    pub free_cpu:       u32,
    pub free_memory_mb: u64,
    pub holders:        Vec<Option<Holder>>, // per GPU, same order as total.gpus: the job or card test it is booked for
    pub gpu_health:     Vec<GpuHealth>, // from the node's last health check; empty without NVML
}

#[derive(Serialize, Deserialize, Debug, Default)]
#[serde(default)]
pub struct RunSummary {
    pub seq_id:        Option<i64>, // absent on older daemons
    pub run_id:        String,
    pub workflow_name: String,
    pub status:        String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancel_requested_at: Option<String>,
    pub jobs:          Vec<JobSummary>,
}

#[derive(Serialize, Deserialize, Debug, Default)]
#[serde(default)]
pub struct JobDetail {
    pub position:   Option<usize>, // same saved declaration position as in JobSummary
    pub job_id:     String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_uuid:   Option<String>,
    pub state:      String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node:       Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_indices: Option<Vec<u32>>,
    pub exit_code:  Option<i64>,
    pub started_at: Option<String>,
    pub ended_at:   Option<String>,
    pub log_path:   Option<String>,
    pub reason:     Option<String>, // which nodes turned it down and why, or why it failed without running
}


#[derive(Serialize, Deserialize, Debug, Default)]
#[serde(default)]
pub struct RunDetail {
    pub seq_id:        Option<i64>, // absent on older daemons
    pub run_id:        String,
    pub workflow_name: String,
    pub status:        String,
    pub created_at:    String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancel_requested_at: Option<String>,
    pub jobs:          Vec<JobDetail>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip_request(res: Request) -> Request {
        let line = serde_json::to_string(&res).unwrap();
        serde_json::from_str(&line).unwrap()
    }

    fn round_trip_response(res: Response) -> Response {
        let line = serde_json::to_string(&res).unwrap();
        serde_json::from_str(&line).unwrap()
    }

    #[test]
    fn ping_pong_round_trip() {
        assert!(matches!(round_trip_request(Request::Ping), Request::Ping));
        assert!(matches!(round_trip_response(Response::Pong), Response::Pong));
    }

    #[test]
    fn submit_round_trip() {
        let req = Request::Submit { spec_yaml: "name: test\njobs: []".into() };
        let Request::Submit { spec_yaml } = round_trip_request(req) else { panic!() };
        assert_eq!(spec_yaml, "name: test\njobs: []");

        let old = r#"{"type":"Submitted","run_id":"r"}"#;
        let reply: Response = serde_json::from_str(old).unwrap();
        assert!(matches!(reply, Response::Submitted { seq_id: None, .. }));
    }

    #[test]
    fn worker_messages_round_trip() {
        let launch = Request::Launch {
            run_id: "r1".into(),
            job: JobSpec { id: "train".into(), command: "true".into(), ..Default::default() },
            allocation: Allocation { cpu: 1, memory_mb: 512, gpus: vec![] },
        };
        let Request::Launch { job, .. } = round_trip_request(launch) else { panic!() };
        assert_eq!(job.id, "train");

        let info = Response::Info(NodeInfo {
            version: "0.1.0".into(),
            pid: 4242,
            socket: "/run/roster.socket".into(),
            running_jobs: 2,
            resources: SystemResources { cpu_cores: 4, memory_mb: 8_000, gpus: vec![] },
            gpu_health: vec![], jobs_survive_restart: false,
        });
        let Response::Info(node) = round_trip_response(info) else { panic!() };
        assert_eq!(node.running_jobs, 2);
        assert_eq!(node.resources.cpu_cores, 4);

        let rejected = Response::Rejected { reason: "'pythn' not found on PATH /usr/bin".into() };
        let Response::Rejected { reason } = round_trip_response(rejected) else { panic!() };
        assert!(reason.contains("pythn"));
    }

    #[test]
    fn ps_result_empty_round_trip() {
        let res = Response::PsResult { runs: vec![] };
        let Response::PsResult { runs } = round_trip_response(res) else { panic!() };
        assert!(runs.is_empty());
    }

    #[test]
    fn overview_keeps_the_saved_job_position() {
        let uuid = "90d6d753-67a6-42de-91b1-5b74fa24e76a";
        let run = RunSummary {
            jobs: vec![JobSummary {
                position: Some(2), job_id: "eval".into(), job_uuid: Some(uuid.into()), state: "Running".into(),
                node: Some("gpu-a".into()), gpu_indices: Some(vec![0]), execution_recorded: true,
            }],
            ..RunSummary::default()
        };
        let reply = round_trip_response(Response::PsResult { runs: vec![run] });
        let Response::PsResult { runs } = reply else { panic!() };
        let job = &runs[0].jobs[0];
        assert_eq!(job.position, Some(2));
        assert_eq!(job.job_id, "eval");
        assert_eq!(job.job_uuid.as_deref(), Some(uuid));
        assert_eq!(job.state, "Running");
        assert!(job.execution_recorded);
        assert_eq!(job.node.as_deref(), Some("gpu-a"));
        assert_eq!(job.gpu_indices.as_deref(), Some(&[0][..]));

        let old: JobSummary = serde_json::from_str(
            r#"{"position":2,"job_id":"eval","state":"Running"}"#
        ).unwrap();
        assert!(old.node.is_none() && old.gpu_indices.is_none());
        assert!(old.job_uuid.is_none());
        assert!(!old.execution_recorded);
    }

    #[test]
    fn status_requires_explicit_job_lookup() {
        let old = r#"{"type":"Status","run_id":"7"}"#;
        let request: Request = serde_json::from_str(old).unwrap();
        assert!(matches!(request, Request::Status { allow_job: false, .. }));
        assert_eq!(serde_json::to_string(&request).unwrap(), old);
        let request = Request::Status { run_id: "90d6d753-67a6-42de-91b1-5b74fa24e76a".into(), allow_job: true };
        assert!(matches!(round_trip_request(request), Request::Status { allow_job: true, .. }));
    }

    #[test]
    fn log_round_trip() {
        let id = "90d6d753-67a6-42de-91b1-5b74fa24e76a";
        let request = Request::LogByUuid { job_uuid: id.into() };
        let Request::LogByUuid { job_uuid } = round_trip_request(request) else { panic!() };
        assert_eq!(job_uuid, id);

        let request = Request::LogTail { run_id: "abc".into(), job_id: "preprocess".into(), bytes: 4096 };
        let Request::LogTail { job_id, bytes, .. } = round_trip_request(request) else { panic!() };
        assert_eq!((job_id.as_str(), bytes), ("preprocess", 4096));

        let res = Response::Log { text: "epoch 1\nloss: nan\n".into() };
        let Response::Log { text } = round_trip_response(res) else { panic!() };
        assert_eq!(text, "epoch 1\nloss: nan\n");
    }

    #[test]
    fn error_round_trip() {
        let res = Response::Error { message: "malformed request".into() };
        let Response::Error { message } = round_trip_response(res) else { panic!() };
        assert_eq!(message, "malformed request");
    }

    #[test]
    fn run_summary_missing_field_defaults_instead_of_failing() {
        let json = r#"{"run_id": "abc-123", "workflow_name": "train"}"#;
        let summary: RunSummary = serde_json::from_str(json).unwrap();
        let detail: RunDetail = serde_json::from_str(json).unwrap();
        assert_eq!(summary.seq_id, None);
        assert!(summary.cancel_requested_at.is_none());
        assert!(summary.jobs.is_empty());
        assert_eq!(detail.seq_id, None);
        assert_eq!(detail.run_id, "abc-123");
        assert_eq!(detail.workflow_name, "train");
        assert_eq!(detail.status, "");
        assert!(detail.cancel_requested_at.is_none());
    }

    #[test]
    fn job_default_missing_optional_fields_defaults_to_none() {
        let json = r#"{"job_id": "train", "state": "Running"}"#;
        let detail: JobDetail = serde_json::from_str(json).unwrap();
        assert_eq!(detail.job_id, "train");
        assert_eq!(detail.state, "Running");
        assert_eq!(detail.position, None);
        assert_eq!(detail.job_uuid, None);
        assert_eq!(detail.node, None);
        assert_eq!(detail.gpu_indices, None);
        assert_eq!(detail.exit_code, None);
        assert_eq!(detail.log_path, None);
    }

    #[test]
    fn run_default_unknown_extra_field_is_ignored_not_rejected() {
        let json = r#"{
            "run_id": "abc-123",
            "workflow_name": "train",
            "status": "Running",
            "created_at": "2026-07-12T00:00:00Z",
            "jobs": [],
            "future_field_this_struct_does_not_know_about": 42
        }"#;
        let detail: RunDetail = serde_json::from_str(json).unwrap();
        assert_eq!(detail.run_id, "abc-123");
        assert_eq!(detail.status, "Running");
    }
}