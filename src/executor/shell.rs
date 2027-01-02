use std::fs;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use async_trait::async_trait;
use nix::sys::signal::{killpg, Signal};
use nix::sys::wait::{waitpid, WaitPidFlag, WaitStatus};
use nix::unistd::Pid;
use nix::errno::Errno;
use tokio::time::{sleep, Duration};

use crate::executor::{Backend, Executor, ExecutorError, PollResult, JobHandle};
use crate::workflow::model::JobInstance;
use crate::paths::job_log_path;
use crate::resource::pool::Allocation;

pub struct ShellExecutor;

#[async_trait]
impl Executor for ShellExecutor {
    /// Spawn `sh -c <command>` with stdout + stderr -> log file
    /// child gets its own process groups via setpgid(0,0), killpg cancels all descendants
    async fn launch(&self, run_id: &str, job: &JobInstance, placement: &Allocation)
            -> Result<JobHandle, ExecutorError> {
        // a launch whose reply was lost, or one from before this daemon restarted, is taken over
        if let Some(handle) = ShellExecutor::find(run_id, &job.job_id).await {
            return Ok(handle);
        }
        check_program(&job.spec.command).map_err(ExecutorError::Rejected)?;
        let log_path = job_log_path(run_id, &job.job_id);

        if let Some(parent) = log_path.parent() {
            fs::create_dir_all(parent).map_err(ExecutorError::LogSetupFailed)?;
        }

        let log_file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .map_err(ExecutorError::LogSetupFailed)?;

        let stderr_file = log_file.try_clone().map_err(ExecutorError::LogSetupFailed)?;

        let gpu_indices: String = placement.gpus
            .iter()
            .map(|gpu_alloc| gpu_alloc.index.to_string())
            .collect::<Vec<_>>()
            .join(",");

        // each job gets a scope, a cgroup that holds everything it starts, inside roster.slice, named after
        // the job so a restarted daemon finds it again; systemd-run execs a wrapper that runs the job and writes
        // its exit code next to the log, since once this daemon is gone nobody else would keep it
        let scope = scopes_available().then(|| unit_name(run_id, &job.job_id));
        let exit_file = scope.as_ref().map(|_| log_path.with_extension("exit"));
        let mut command = match (&scope, &exit_file) {
            (Some(unit), Some(exit_file)) => {
                let mut command = Command::new("systemd-run");
                command.args(["--user", "--scope", "--quiet", "--collect", "--slice", SLICE, "--unit", unit]);
                if supports_expand_environment().await.map_err(ExecutorError::SpawnFailed)? {
                    command.arg("--expand-environment=no");
                }
                command.args(["-p", "TimeoutStopSec=5", "sh", "-c", EXIT_WRAPPER, "roster", &job.spec.command]);
                command.arg(exit_file);
                command
            }
            _ => {
                let mut command = Command::new("sh");
                command.arg("-c").arg(&job.spec.command);
                command
            }
        };
        command
            .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID") // number GPUs as NVML does, so the indices name the booked cards
            .env("CUDA_VISIBLE_DEVICES", &gpu_indices)
            .env("ROSTER_GPUS", placement.gpus.len().to_string()) // how many cards it got, e.g. for --tensor-parallel-size
            .env("ROSTER_BIN", std::env::current_exe().unwrap_or_default()) // this roster, e.g. for `roster qualify`
            // Python buffers stdout into a file, so prints would reach the log late and after a crash's traceback
            .env("PYTHONUNBUFFERED", "1")
            .stdout(log_file)
            .stderr(stderr_file);

        // setpgid(0, 0) runs in child after fork before exec
        // give the child its own process group (pgid == pid), cancel use killpg(pgid, sig) group
        unsafe {
            command.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let child = command.spawn().map_err(ExecutorError::SpawnFailed)?;
        let host_pid = child.id();

        // Drop child handle - process continues running independently
        // poll() via waitpid reaps the zombie when it exits
        drop(child);

        tracing::info!(host_pid, job_id = %job.job_id, cuda_visible_devices = %gpu_indices, ?scope, "job launched");
        Ok(JobHandle::process(host_pid, scope, exit_file))
    }

    async fn poll(&self, handle: &JobHandle) -> Result<PollResult, ExecutorError> {
        let Backend::Process { scope, exit_file, exit } = &handle.backend else {
            return Err(ExecutorError::WaitFailed(std::io::Error::other("not a local process handle")));
        };

        // Only one poll can reap the child. Keep its exit for every clone of this handle.
        let mut cached = exit.lock().await;
        if let Some(exit_code) = *cached {
            return Ok(PollResult::Exited { exit_code });
        }
        let result = match (scope, exit_file) {
            (Some(unit), Some(path)) => poll_scope(handle.host_pid, unit, path).await,
            _ => poll_child(handle.host_pid)?,
        };
        if let PollResult::Exited { exit_code } = result {
            *cached = Some(exit_code);
        }
        Ok(result)
    }

    /// A scope: systemd sends SIGTERM to everything in it and SIGKILL after 5 s; systemd-run registers it a few ms
    /// after the launch returns, so a stop that finds no scope is tried again for 1 s while the job's process lives;
    /// without one: SIGTERM to the process group, SIGKILL after 5 s, pgid == pid
    async fn cancel(&self, handle: &JobHandle) -> Result<(), ExecutorError> {
        if let Some(unit) = handle.scope() {
            for _ in 0..50 {
                if stop_scope(unit).await || !still_alive(handle.host_pid) {
                    return Ok(());
                }
                sleep(Duration::from_millis(20)).await;
            }
            return Err(ExecutorError::KillFailed(std::io::Error::other(format!("systemd has no scope {}", unit))));
        }
        let pgid = Pid::from_raw(handle.host_pid as i32);

        killpg(pgid, Signal::SIGTERM)
            .map_err(|error| ExecutorError::KillFailed(error.into()))?;

        sleep(Duration::from_secs(5)).await;

        // SIGKILL, force kill if still alive, ignore error
        let _ = killpg(pgid, Signal::SIGKILL);
        Ok(())
    }

    async fn tail(&self, run_id: &str, job_id: &str, bytes: u64) -> Result<String, ExecutorError> {
        read_tail(&job_log_path(run_id, job_id), bytes).map_err(ExecutorError::LogReadFailed)
    }
}

impl ShellExecutor {
    /// A job started earlier, e.g. before this daemon restarted: its scope while it runs, or its exit file
    /// once it ended; None when neither exists, or without systemd
    pub async fn find(run_id: &str, job_id: &str) -> Option<JobHandle> {
        if !scopes_available() {
            return None;
        }
        let unit = unit_name(run_id, job_id);
        let exit_file = job_log_path(run_id, job_id).with_extension("exit");
        let pid = scope_pids(&unit).await.into_iter().min(); // the oldest, normally the wrapper
        if pid.is_none() && !exit_file.exists() {
            return None;
        }
        Some(JobHandle::process(pid.unwrap_or(0), Some(unit), Some(exit_file)))
    }
}

/// First line of a log's end when the log is longer than what was asked for
pub const CUT_NOTICE: &str = "[earlier output cut]";

/// The end of a file, at most `bytes` long; when the file is longer, it starts at the next whole line
/// after CUT_NOTICE
fn read_tail(path: &Path, bytes: u64) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path)?;
    let start = file.metadata()?.len().saturating_sub(bytes);
    file.seek(SeekFrom::Start(start))?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;
    let text = String::from_utf8_lossy(&buffer);
    if start == 0 {
        return Ok(text.into_owned());
    }
    let whole_lines = text.split_once('\n').map_or("", |(_, rest)| rest);
    Ok(format!("{}\n{}", CUT_NOTICE, whole_lines))
}

/// Runs the job, then writes its exit code through a temp file, so a reader never sees half of it
const EXIT_WRAPPER: &str = r#"sh -c "$1"; code=$?; echo $code > "$2.tmp" && mv "$2.tmp" "$2"; exit $code"#;

/// Running while our own child is alive: systemd-run still setting the scope up, then the wrapper;
/// done once the wrapper wrote the exit code, and stopping the scope then ends whatever the job left behind;
/// after a restart the job is no child of ours, so running while any process of its scope is alive;
/// otherwise ended without a code (a cancel, a kill of the wrapper, or a reboot)
async fn poll_scope(host_pid: u32, unit: &str, exit_file: &Path) -> PollResult {
    if host_pid > 0 && matches!(waitpid(Pid::from_raw(host_pid as i32), Some(WaitPidFlag::WNOHANG)), Ok(WaitStatus::StillAlive)) {
        return PollResult::Running;
    }
    if let Some(exit_code) = read_exit_code(exit_file) {
        stop_scope(unit).await;
        return PollResult::Exited { exit_code };
    }
    if in_scope(host_pid, unit) || !scope_pids(unit).await.is_empty() {
        return PollResult::Running;
    }
    PollResult::Exited { exit_code: -1 }
}

/// The code the wrapper wrote; 128 + N, how a shell reports death by signal N, becomes -1 as before
fn read_exit_code(exit_file: &Path) -> Option<i32> {
    let code: i32 = fs::read_to_string(exit_file).ok()?.trim().parse().ok()?;
    Some(if (129..=192).contains(&code) { -1 } else { code })
}

/// Cheap while the job runs: the process still lives in the job's scope
fn in_scope(pid: u32, unit: &str) -> bool {
    let scope = format!("/{}.scope", unit);
    pid > 0 && fs::read_to_string(format!("/proc/{}/cgroup", pid)).is_ok_and(|text| text.contains(&scope))
}

/// The processes in a job's scope; empty once the scope is gone
async fn scope_pids(unit: &str) -> Vec<u32> {
    let output = tokio::process::Command::new("systemctl")
        .args(["--user", "show", "-p", "ControlGroup", "--value", &format!("{}.scope", unit)])
        .output()
        .await;
    let Ok(output) = output else { return Vec::new() };
    let group = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if group.is_empty() {
        return Vec::new();
    }
    fs::read_to_string(format!("/sys/fs/cgroup{}/cgroup.procs", group))
        .unwrap_or_default()
        .lines()
        .filter_map(|pid| pid.parse().ok())
        .collect()
}

/// Without systemd: non-blocking check of our child via waitpid(WNOHANG)
fn poll_child(host_pid: u32) -> Result<PollResult, ExecutorError> {
    match waitpid(Pid::from_raw(host_pid as i32), Some(WaitPidFlag::WNOHANG)) {
        Ok(WaitStatus::StillAlive) => Ok(PollResult::Running),
        Ok(WaitStatus::Exited(_, exit_code)) => Ok(PollResult::Exited { exit_code }),
        Ok(WaitStatus::Signaled(_, _, _)) => Ok(PollResult::Exited { exit_code: -1 }),
        Ok(_) => Ok(PollResult::Running),
        Err(Errno::ECHILD) => Ok(PollResult::Exited { exit_code: 0 }), // already reaped by tokio
        Err(nix_error) => Err(ExecutorError::WaitFailed(nix_error.into())),
    }
}

/// The same name for the same job on every call, so a restarted daemon finds it again;
/// bytes a unit name can't hold become _XX, which keeps different ids apart
fn unit_name(run_id: &str, job_id: &str) -> String {
    let escape = |id: &str| id.bytes().map(|byte| {
        if byte.is_ascii_alphanumeric() || byte == b'-' { (byte as char).to_string() } else { format!("_{:02x}", byte) }
    }).collect::<String>();
    format!("roster-{}-{}", escape(run_id), escape(job_id))
}

/// Parent of every job's scope; its memory cap keeps all jobs together within what the pool books
const SLICE: &str = "roster.slice";

/// Cap the RAM all jobs on this machine may use together, so the system and the daemon keep the rest;
/// no swap either, since Fedora's zram swap would take that RAM anyway; no per-job caps
pub fn limit_jobs(memory_mb: u64) {
    if !scopes_available() {
        return;
    }
    let memory = format!("MemoryMax={}M", memory_mb);
    match Command::new("systemctl")
        .args(["--user", "set-property", "--runtime", SLICE, &memory, "MemorySwapMax=0"])
        .status()
    {
        Ok(status) if status.success() => tracing::info!(memory_mb, "jobs limited together in {}", SLICE),
        other => tracing::warn!(?other, "could not limit {}, jobs run without a memory cap", SLICE),
    }
}

/// Whether jobs can run in systemd scopes, which outlive this daemon; probed once by running `true` in one
pub fn scopes_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let available = Command::new("systemd-run")
            .args(["--user", "--scope", "--quiet", "true"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !available {
            tracing::warn!("no systemd user manager: jobs run without cgroups");
        }
        available
    })
}

/// systemd-run 258+ expands scope arguments before sh sees them. Older workers may lack the switch.
/// Cache a successful check per daemon and retry a failed check on the next launch.
async fn supports_expand_environment() -> std::io::Result<bool> {
    static SUPPORTED: tokio::sync::OnceCell<bool> = tokio::sync::OnceCell::const_new();
    SUPPORTED.get_or_try_init(|| async {
        let help = tokio::process::Command::new("systemd-run").arg("--help").output().await?;
        let options = String::from_utf8_lossy(&help.stdout);
        if !help.status.success() || !options.contains("--scope") {
            return Err(std::io::Error::other("could not read systemd-run options"));
        }
        Ok(options.contains("--expand-environment="))
    }).await.copied()
}

/// Words sh runs itself, so there's no file to look for
const SHELL_WORDS: &[&str] = &[
    ".", ":", "[", "alias", "break", "case", "cd", "command", "continue", "eval", "exec", "exit", "export",
    "for", "if", "read", "readonly", "return", "set", "shift", "source", "test", "time", "trap", "ulimit",
    "umask", "unset", "until", "wait", "while",
];

/// Whether the program a job's command starts with is on this machine, so a node without it turns the job
/// down instead of failing it with exit 127; jobs inherit this daemon's PATH and working directory, so the
/// lookup here is the one sh would do. A first word sh expands or runs itself is left for sh to judge
fn check_program(command: &str) -> Result<(), String> {
    let words: Vec<&str> = command.split_whitespace().collect();
    let assignments = words.iter().take_while(|word| is_assignment(word)).count();
    // `PATH=... prog` looks prog up on its own PATH
    if words[..assignments].iter().any(|word| word.starts_with("PATH=")) {
        return Ok(());
    }
    let Some(&program) = words.get(assignments) else {
        return Ok(());
    };
    if SHELL_WORDS.contains(&program) || program.contains(|c: char| "$`'\"\\(){}[]*?~;&|<>!#=".contains(c)) {
        return Ok(());
    }

    if program.contains('/') {
        let cwd = std::env::current_dir().unwrap_or_default();
        return match is_executable(&cwd.join(program)) {
            true  => Ok(()),
            false => Err(format!("'{}' is not an executable file (working directory {})", program, cwd.display())),
        };
    }
    let path = std::env::var("PATH").unwrap_or_default();
    match std::env::split_paths(&path).any(|dir| is_executable(&dir.join(program))) {
        true  => Ok(()),
        false => Err(format!("'{}' not found on PATH {} (jobs don't read .bashrc; give the program's full path)", program, path)),
    }
}

/// `NAME=value` before a command sets a variable for it
fn is_assignment(word: &str) -> bool {
    match word.split_once('=') {
        Some((name, _)) => name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
        None => false,
    }
}

fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

/// Stop a job's scope, killing whatever it left running (SIGTERM, SIGKILL after 5 s);
/// returns once the scope is gone, so its resources can be reused; false when systemd has no such scope
async fn stop_scope(unit: &str) -> bool {
    tokio::process::Command::new("systemctl")
        .args(["--user", "stop", &format!("{}.scope", unit)])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok_and(|status| status.success())
}

/// A child this daemon started that hasn't exited; false for one started before a restart, which isn't its child
fn still_alive(host_pid: u32) -> bool {
    host_pid > 0 && matches!(waitpid(Pid::from_raw(host_pid as i32), Some(WaitPidFlag::WNOHANG)), Ok(WaitStatus::StillAlive))
}

// tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::spec::JobSpec;
    use crate::resource::pool::GpuAllocation;

    fn make_job(id: &str, command: &str) -> JobInstance {
        JobInstance::new(
            JobSpec {
                id:         id.into(),
                command:    command.into(),
                ..Default::default()
            },
            0, // job_seq
        )
    }

    fn cpu_only_placement() -> Allocation {
        Allocation { cpu: 1, memory_mb: 512, gpus: vec![] }
    }

    /// A fresh run id per test run: a job's exit file outlives it, and a launch takes over a finished job of the same ids
    fn run_id(name: &str) -> String {
        format!("{}-{}", name, uuid::Uuid::new_v4().simple())
    }

    #[tokio::test]
    async fn launch_and_poll_sleep() {
        let executor = ShellExecutor;
        let job = make_job("sleep_job", "sleep 2");
        let run = run_id("test-run-001");
        let handle = executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();

        assert!(handle.host_pid > 0);

        let result = executor.poll(&handle).await.unwrap();
        assert!(matches!(result, PollResult::Running));

        tokio::time::sleep(Duration::from_secs(4)).await; // wait for finish

        let result = executor.poll(&handle).await.unwrap();
        assert!(matches!(result, PollResult::Exited { .. }));
    }

    #[tokio::test]
    async fn launch_echo_writes_log() {
        let executor = ShellExecutor;
        let job = make_job("echo-job", "echo hello_roster");
        let run = run_id("test-run-002");
        let handle = executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();

        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = executor.poll(&handle).await; // reap zombie

        let log_path = job_log_path(&run, "echo-job");
        let contents = fs::read_to_string(&log_path).unwrap();
        assert!(contents.contains("hello_roster"));
    }

    #[tokio::test]
    async fn only_the_job_shell_expands_dollar_expressions() {
        let run = run_id("test-run-expansion");
        let job = make_job("train", r#"OUT=/scratch/run7; printf '%s\n' "${OUT}/ckpt" '${paths.root}' '$$'"#);
        let handle = ShellExecutor.launch(&run, &job, &cpu_only_placement()).await.unwrap();
        let code = tokio::time::timeout(Duration::from_secs(5), wait_exit(&ShellExecutor, &handle)).await.unwrap();
        assert_eq!(code, 0);
        let log = fs::read_to_string(job_log_path(&run, "train")).unwrap();
        assert_eq!(log, "/scratch/run7/ckpt\n${paths.root}\n$$\n");
    }

    #[tokio::test]
    async fn cancel_kills_process() {
        let executor = ShellExecutor;
        let job = make_job("cancel-job", "sleep 60");
        let run = run_id("test-run-003");
        let handle = executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();

        executor.cancel(&handle).await.unwrap();

        let result = executor.poll(&handle).await.unwrap();
        assert!(matches!(result, PollResult::Exited { .. }));
    }

    #[tokio::test]
    async fn a_scope_systemd_never_registered_is_not_reported_stopped_while_its_process_lives() {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let handle = JobHandle::process(child.id(), Some("roster-test-never-registered".into()), None);
        assert!(ShellExecutor.cancel(&handle).await.is_err()); // tried for 1 s, then says so
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(ShellExecutor.cancel(&handle).await.is_ok()); // its process is gone: nothing left to stop
    }

    #[tokio::test]
    async fn cuda_visible_devices_set_from_placement() {
        let executor = ShellExecutor;
        let job = make_job("gpu-echo-job", "echo cuda=$CUDA_VISIBLE_DEVICES python=$PYTHONUNBUFFERED");
        let placement = Allocation {
            cpu: 1,
            memory_mb: 512,
            gpus: vec![GpuAllocation { index: 1, vram_mb: 4000 }],
        };
        let run = run_id("test-run-004");
        let handle = executor.launch(&run, &job, &placement).await.unwrap();

        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = executor.poll(&handle).await.unwrap();

        let log_path = job_log_path(&run, "gpu-echo-job");
        let contents = fs::read_to_string(&log_path).unwrap();
        assert!(contents.contains("cuda=1 python=1"), "{}", contents);
    }

    #[tokio::test]
    async fn cloned_handles_keep_the_first_child_exit() {
        for (command, expected) in [("exit 7", 7), ("kill -TERM $$", -1), ("exit 0", 0)] {
            let child = Command::new("sh").args(["-c", command]).spawn().unwrap();
            let handle = JobHandle::process(child.id(), None, None);
            drop(child); // the executor reaps it with waitpid
            let other = handle.clone();

            let first = tokio::time::timeout(Duration::from_secs(5), wait_exit(&ShellExecutor, &handle)).await.unwrap();
            assert_eq!(first, expected);
            let next = ShellExecutor.poll(&other).await.unwrap();
            assert!(matches!(next, PollResult::Exited { exit_code } if exit_code == expected), "{next:?}");
        }
    }

    // the tests below need a systemd user manager; without one they pass trivially

    async fn wait_exit(executor: &ShellExecutor, handle: &JobHandle) -> i32 {
        loop {
            if let PollResult::Exited { exit_code } = executor.poll(handle).await.unwrap() {
                return exit_code;
            }
            sleep(Duration::from_millis(100)).await;
        }
    }

    #[tokio::test]
    async fn the_exit_code_outlives_the_daemon() {
        if !scopes_available() {
            return;
        }
        let executor = ShellExecutor;
        let run = run_id("test-run-exit");
        let handle = executor.launch(&run, &make_job("seven", "sleep 1; exit 7"), &cpu_only_placement()).await.unwrap();
        assert!(handle.scope().is_some());
        assert_eq!(wait_exit(&executor, &handle).await, 7);
        // what a restarted daemon finds: the scope is gone, the exit file is not
        let found = ShellExecutor::find(&run, "seven").await.unwrap();
        assert_eq!(wait_exit(&executor, &found).await, 7);
    }

    #[tokio::test]
    async fn a_restarted_daemon_finds_its_running_job() {
        if !scopes_available() {
            return;
        }
        let executor = ShellExecutor;
        let job = make_job("long", "sleep 30");
        let run = run_id("test-run-find");
        executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();

        // all a restarted daemon has are the run and job ids; the scope exists once systemd-run set it up
        let mut found = None;
        for _ in 0..50 {
            found = ShellExecutor::find(&run, "long").await;
            if found.is_some() {
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }
        let handle = found.unwrap();
        assert!(matches!(executor.poll(&handle).await.unwrap(), PollResult::Running));
        let again = executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();
        assert_eq!(again.host_pid, handle.host_pid); // taken over, not started twice

        executor.cancel(&handle).await.unwrap();
        assert_eq!(wait_exit(&executor, &handle).await, -1);
        assert!(ShellExecutor::find(&run, "long").await.is_none());
    }

    #[tokio::test]
    async fn exit_stops_what_the_job_left_running() {
        if !scopes_available() {
            return;
        }
        let executor = ShellExecutor;
        let pid_file = std::env::temp_dir().join(format!("roster-{}.pid", uuid::Uuid::new_v4()));
        // setsid leaves the process group, so killpg alone would miss it
        let job = make_job("leaver", &format!("setsid sleep 300 & echo $! > {}", pid_file.display()));
        let run = run_id("test-run-leaver");
        let handle = executor.launch(&run, &job, &cpu_only_placement()).await.unwrap();
        assert!(handle.scope().is_some());
        assert_eq!(wait_exit(&executor, &handle).await, 0);

        let pid: i32 = fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
        fs::remove_file(&pid_file).unwrap();
        for _ in 0..20 {
            if nix::sys::signal::kill(Pid::from_raw(pid), None).is_err() {
                return;
            }
            sleep(Duration::from_millis(100)).await;
        }
        panic!("pid {} outlived its job", pid);
    }

    #[test]
    fn a_command_is_checked_by_its_first_program() {
        assert!(check_program("sh -c true").is_ok());
        assert!(check_program("/bin/sh -c true").is_ok());
        assert!(check_program("NCCL_DEBUG=INFO sh -c true").is_ok());
        let reason = check_program("no-such-program-1f2e --flag").unwrap_err();
        assert!(reason.contains("not found on PATH") && reason.contains(".bashrc"), "{}", reason);
        assert!(check_program("NCCL_DEBUG=INFO no-such-program-1f2e").is_err());
        assert!(check_program("/no/such/dir/train.sh").unwrap_err().contains("not an executable file"));
        // cargo runs tests in the crate root, where Cargo.toml is a file but not executable
        assert!(check_program("./Cargo.toml").is_err());
    }

    #[test]
    fn what_sh_expands_or_runs_itself_is_left_to_sh() {
        for command in ["\"$ROSTER_BIN\" qualify --index 0", "cd /tmp && no-such-program-1f2e",
                        "PATH=/opt/x no-such-program-1f2e", "(no-such-program-1f2e)", "~/bin/train", ""] {
            assert!(check_program(command).is_ok(), "{}", command);
        }
    }

    #[test]
    fn a_long_log_is_cut_at_a_line() {
        let path = std::env::temp_dir().join(format!("roster-tail-{}.log", uuid::Uuid::new_v4()));
        fs::write(&path, (1..=1000).map(|n| format!("line {}\n", n)).collect::<String>()).unwrap();
        assert!(read_tail(&path, 1 << 20).unwrap().starts_with("line 1\n"));

        let tail = read_tail(&path, 30).unwrap();
        assert_eq!(tail, "[earlier output cut]\nline 998\nline 999\nline 1000\n");
        fs::remove_file(&path).unwrap();
        assert!(read_tail(&path, 30).is_err());
    }

    #[tokio::test]
    async fn a_missing_program_is_rejected_before_launch() {
        let job = make_job("typo", "no-such-program-1f2e");
        let run = run_id("test-run-typo");
        let result = ShellExecutor.launch(&run, &job, &cpu_only_placement()).await;
        assert!(matches!(result, Err(ExecutorError::Rejected(_))));
        assert!(!job_log_path(&run, "typo").exists());
    }
}
