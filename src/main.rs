use std::io::IsTerminal;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{bail, Context};
use chrono::{DateTime, Local, TimeDelta};
use clap::{Parser, Subcommand};
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use tokio::net::UnixStream;
use tokio::time::{sleep, Duration, Instant};
use tracing_subscriber::EnvFilter;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use roster::ipc::client;
use roster::ipc::protocol::{parse_cancel_id, JobDetail, NodeInfo, NodeStatus, Request, Response, RunDetail, RunSummary};
use roster::node;
use roster::paths::{daemon_log_path, nodes_path, socket_path, unit_path};
use roster::resource::discovery::{self, SystemResources};
use roster::scheduler::QUALIFY_EVERY;
use roster::workflow::model::JobState;

#[derive(Parser)]
#[command(name = "roster", about = "GPU-aware workflow scheduler")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Start this machine's daemon in the background
    Start {
        #[arg(long, help = "declared inventory (YAML or JSON) instead of discovering this machine's")]
        resources: Option<PathBuf>,
        #[arg(long, value_parser = parse_period, help = QUALIFY_EVERY_HELP)]
        qualify_every: Option<TimeDelta>,
        #[arg(long, help = "run in this process, e.g. under systemd or in a container")]
        foreground: bool,
    },
    /// Stop this machine's daemon; without systemd it refuses while jobs are running
    Stop {
        #[arg(long, help = "stop anyway; running jobs keep running untracked")]
        force: bool,
    },
    /// Stop and start this machine's daemon
    Restart {
        #[arg(long, help = "declared inventory (YAML or JSON) instead of discovering this machine's")]
        resources: Option<PathBuf>,
        #[arg(long, value_parser = parse_period, help = QUALIFY_EVERY_HELP)]
        qualify_every: Option<TimeDelta>,
        #[arg(long, help = "restart anyway; running jobs keep running untracked")]
        force: bool,
    },
    /// Run this machine's daemon under systemd: now, at boot, and after logout
    Enable {
        #[arg(long, help = "declared inventory (YAML or JSON) instead of discovering this machine's")]
        resources: Option<PathBuf>,
    },
    /// Undo `enable`: stop the daemon and remove its systemd unit; refuses while jobs are running
    Disable {
        #[arg(long, help = "disable anyway; running jobs keep running untracked")]
        force: bool,
    },
    // Kept for existing clients, including the SSH setup in node::add.
    #[command(hide = true)]
    Info {
        #[arg(help = "node name, see `roster node`")]
        node: Option<String>,
        #[arg(long, help = "print JSON; for this machine, as read by `node add`")]
        json: bool,
    },
    /// List nodes or inspect one node
    #[command(args_conflicts_with_subcommands = true)]
    Node {
        #[arg(help = "node name, use `-- NAME` if it matches a subcommand")]
        name: Option<String>,
        #[arg(long, help = "print node status as JSON")]
        json: bool,
        #[command(subcommand)]
        command: Option<NodeCommand>,
    },
    /// Stream job changes here or over an existing worker tunnel
    Watch { node: Option<String> },
    /// Manage GPUs on a node
    Gpu {
        #[command(subcommand)]
        command: GpuCommand,
    },
    /// Test one GPU and report to this machine's daemon; roster runs it on idle cards
    #[command(hide = true)]
    Qualify {
        #[arg(long)]
        index: u32,
        #[arg(long)]
        uuid: Option<String>,
        #[arg(long, help = "also run DCGM's longer level 2 diagnostic where installed")]
        retest: bool,
    },
    /// Queue a single command on one GPU, e.g. roster run -- python train.py
    Run {
        #[arg(long, help = "Run on CPU only", conflicts_with = "vram_mb")]
        cpu: bool,
        #[arg(long, help = "Minimum GPU capacity in MiB")]
        vram_mb: Option<u64>,
        #[arg(long, help = "Absolute directory on the worker (default: your current directory)")]
        cwd: Option<PathBuf>,
        #[arg(last = true, required = true, num_args = 1.., value_name = "COMMAND")]
        command: Vec<String>,
    },
    /// Submit a workflow YAML
    Submit {
        #[arg(help = "path to workflow YAML")]
        file: String,
    },
    /// List runs or inspect one run or job
    Status {
        #[arg(value_name = "RUN|RUN/JOB|JOB_UUID",
              help = "Run number, full run or job UUID, or RUN/JOB. Use 1/2 for run 1's second job in YAML order")]
        id: Option<String>,
    },
    /// Print the last 1 MiB of a job's log, or follow it from the beginning
    #[command(alias = "logs")]
    Log {
        #[arg(short, long, help = "Read from the beginning and follow until the job ends")]
        follow: bool,
        #[arg(value_name = "RUN/JOB|JOB_UUID",
              help = "Full job UUID, run number/job name or run UUID/job name. Use 1/2 for run 1's second job in YAML order")]
        id: String,
    },
    /// Cancel a run
    Cancel {
        #[arg(value_name = "RUN_UUID", value_parser = parse_cancel_id, help = "Full UUID from 'roster status'")]
        id: String,
    },
}

const QUALIFY_EVERY_HELP: &str = "test idle GPUs again this long after their last test, e.g. 10m [default: 24h]; \
    a controller's applies to its nodes' GPUs";

#[derive(Subcommand)]
enum NodeCommand {
    /// Start roster on a machine you reach over ssh and add it; takes effect on `roster restart`
    Add {
        #[arg(help = "ssh destination, e.g. user@host or a ~/.ssh/config alias")]
        target: String,
        #[arg(long, help = "node name, defaults to the ssh destination")]
        name: Option<String>,
    },
    #[command(hide = true)]
    Ls,
    /// Remove a node; takes effect on `roster restart`
    Rm {
        #[arg(help = "node name")]
        name: String,
    },
}

#[derive(Subcommand)]
enum GpuCommand {
    /// Put a quarantined GPU back in service
    Clear {
        #[arg(help = "node name, see `roster node`; `local` for this machine")]
        node: String,
        #[arg(help = "GPU index on that node")]
        gpu: u32,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(std::io::stderr) // stdout carries command output, e.g. `info --json`
        .with_ansi(std::io::stderr().is_terminal()) // plain text in daemon.log
        .init();
    let cli = Cli::parse();

    match cli.command {
        Command::Start { resources, qualify_every, foreground: true } => {
            // before opening tunnels, which would take over a running daemon's tunnel sockets
            if let Some(info) = daemon_info().await? {
                bail!("a daemon is already running here (pid {})", info.pid);
            }
            let resources = load_resources(resources)?;
            let (nodes, pools) = node::connect(node::load(&nodes_path())?, &resources).await?;
            roster::daemon::run(resources, nodes, pools, qualify_every.unwrap_or(QUALIFY_EVERY)).await?;
        },
        Command::Start { resources, qualify_every, foreground: false } => start(resources, qualify_every).await?,
        Command::Enable { resources } => enable(resources).await?,
        Command::Disable { force } => disable(force).await?,
        Command::Stop { force } => stop(force).await?,
        Command::Restart { resources, qualify_every, force } => {
            refuse_flags_under_systemd(&resources, &qualify_every)?; // before stopping, so a refusal leaves it running
            stop(force).await?;
            start(resources, qualify_every).await?;
        },
        Command::Info { node: None, json } => {
            let info = daemon_info().await?
                .context("no daemon is running here, start it with `roster start`")?;
            if json {
                println!("{}", serde_json::to_string(&info)?);
            } else {
                print_info(&info);
            }
        },
        Command::Info { node: Some(name), json }
        | Command::Node { name: Some(name), json, .. } => {
            let status = node_statuses().await?.into_iter().find(|status| status.name == name)
                .with_context(|| format!("no node '{}' in this daemon, see `roster node`", name))?;
            if json {
                println!("{}", serde_json::to_string(&status)?);
            } else {
                print_node(&status);
            }
        },
        Command::Node { command: Some(NodeCommand::Add { target, name }), .. } => {
            let info = node::add(&nodes_path(), &target, name).await?;
            println!("added {}: {} cores, {} MB, {} GPUs; run `roster restart` to use it",
                     target, info.resources.cpu_cores, info.resources.memory_mb, info.resources.gpus.len());
        },
        Command::Node { command: None | Some(NodeCommand::Ls), json, .. } => list_nodes(json).await?,
        Command::Watch { node } => watch(node).await?,
        Command::Qualify { index, uuid, retest } => roster::resource::qualify::run(index, uuid, retest).await?,
        Command::Gpu { command: GpuCommand::Clear { node, gpu } } => {
            match client::send(Request::ClearGpu { node: Some(node.clone()), gpu }).await? {
                Response::GpuCleared => println!("GPU {} on {} is back in service", gpu, node),
                Response::Error { message } => bail!("{}", message),
                other => bail!("unexpected reply: {:?}", other),
            }
        },
        Command::Node { command: Some(NodeCommand::Rm { name }), .. } => {
            node::remove(&nodes_path(), &name)?;
            println!("removed {}; run `roster restart` to apply", name);
        },
        Command::Submit { file } => {
            let spec_yaml = tokio::fs::read_to_string(&file).await
                .map_err(|error| anyhow::anyhow!("failed to read {}: {}", file, error))?;
            submit(spec_yaml).await?;
        },
        Command::Run { cpu, vram_mb, cwd, command } => {
            let cwd = match cwd { Some(path) => path, None => std::env::current_dir()? };
            submit(single_job(&command, &cwd, cpu, vram_mb.unwrap_or(0))?).await?;
        },
        Command::Status { id } => {
            let uuid = id.as_deref().filter(|s| {
                s.len() == uuid::fmt::Hyphenated::LENGTH && uuid::Uuid::try_parse(s).is_ok()
            });
            let (request, mut job) = match id.as_deref() {
                None => (Request::Ps, None),
                Some(target) => match target.split_once('/') {
                    Some(("", _) | (_, "")) => bail!("status requires RUN, RUN/JOB or a full job UUID"),
                    Some((run, job)) => (Request::Status { run_id: run.into(), allow_job: false }, Some((run, job))),
                    None => (Request::Status { run_id: target.into(), allow_job: uuid.is_some() }, None),
                },
            };
            match client::send(request).await? {
                Response::PsResult { runs } if id.is_none() => write_runs(std::io::stdout().lock(), runs, stdout_columns())?,
                Response::StatusResult { run } if id.is_some() => {
                    let name;
                    if let Some(id) = uuid.filter(|id| !run.run_id.eq_ignore_ascii_case(id)) {
                        let mut matches = run.jobs.iter().filter(|row| {
                            row.job_uuid.as_deref().is_some_and(|uuid| uuid.eq_ignore_ascii_case(id))
                        });
                        name = matches.next().context("job UUID missing from status reply")?.job_id.clone();
                        if matches.next().is_some() { bail!("ambiguous job UUID in status reply"); }
                        job = Some((id, &name));
                    }
                    write_run(std::io::stdout().lock(), run, job, stdout_columns(), Local::now())?;
                }
                Response::Error { message } => bail!("{}", message),
                _ => bail!("unexpected status reply"),
            }
        },
        Command::Log { id, follow: true } => follow_log(id).await?,
        Command::Log { id, follow: false } => {
            let request = match id.split_once('/') {
                Some((run, job)) if !run.is_empty() && !job.is_empty() => {
                    Request::Logs { run_id: run.into(), job_id: job.into() }
                }
                None if id.len() == uuid::fmt::Hyphenated::LENGTH && uuid::Uuid::try_parse(&id).is_ok() => {
                    Request::LogByUuid { job_uuid: id }
                }
                _ => bail!("log requires RUN/JOB or a full job UUID, e.g. roster log 1/2"),
            };
            match client::send(request).await? {
                // A closed pipe, e.g. roster log ... | head, ends the output.
                Response::Log { text } => { let _ = std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes()); }
                Response::Error { message } => bail!("{}", message),
                other => bail!("unexpected reply: {:?}", other),
            }
        },
        Command::Cancel { id } => {
            match client::send(Request::Cancel { run_id: id }).await? {
                Response::Cancelled { run_id, stopped, waiting, errors } => {
                    if stopped + waiting == 0 && errors.is_empty() {
                        println!("{}: every job had already ended", run_id);
                    } else {
                        println!("{}: {} running jobs stopped, {} waiting jobs cancelled", run_id, stopped, waiting);
                    }
                    for error in &errors {
                        println!("not stopped: {}", error);
                    }
                    if !errors.is_empty() {
                        bail!("run `roster cancel {}` again once those nodes are back", run_id);
                    }
                },
                Response::Error { message } => bail!("{}", message),
                other => bail!("unexpected reply: {:?}", other),
            }
        },
    }

    Ok(())
}

/// Submit literal arguments through the same shell executor as YAML workflows.
fn single_job(args: &[String], cwd: &Path, cpu: bool, vram_mb: u64) -> anyhow::Result<String> {
    use roster::workflow::spec::{WorkflowSpec, JobSpec, ResourceSpec};

    let program = args.first().filter(|s| !s.is_empty()).context("missing command")?;
    if !cwd.is_absolute() {
        bail!("--cwd must be an absolute path on the worker");
    }
    let dir = cwd.to_str().context("working directory must be UTF-8")?;
    let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
    let command = args.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ");
    let job = JobSpec {
        id: "run".into(),
        command: format!("cd {} && exec {command}", quote(dir)),
        resources: ResourceSpec { gpu: u32::from(!cpu), vram_mb, ..Default::default() },
        ..Default::default()
    };
    let name = Path::new(program).file_name().context("missing program name")?.to_string_lossy().into_owned();
    Ok(serde_yaml::to_string(&WorkflowSpec { name, jobs: vec![job] })?)
}

async fn submit(spec_yaml: String) -> anyhow::Result<()> {
    match client::send(Request::Submit { spec_yaml }).await? {
        Response::Submitted { run_id, seq_id: Some(id) } => println!("Submitted run #{id}  {run_id}"),
        Response::Submitted { run_id, seq_id: None } => println!("Submitted run {run_id}"),
        Response::Error { message } => bail!("{}", message),
        other => bail!("unexpected reply: {:?}", other),
    }
    Ok(())
}

/// A declared inventory file, or this machine's discovered one
fn load_resources(path: Option<PathBuf>) -> anyhow::Result<SystemResources> {
    let Some(path) = path else { return Ok(discovery::discover()) };
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    serde_yaml::from_str(&text)
        .with_context(|| format!("invalid resources file {}", path.display()))
}

/// Ask this machine's daemon about itself; None when nothing listens on the socket
async fn daemon_info() -> anyhow::Result<Option<NodeInfo>> {
    let Ok(stream) = UnixStream::connect(socket_path()).await else { return Ok(None) };
    match client::exchange(stream, Request::Info).await? {
        Response::Info(info) => Ok(Some(info)),
        other => bail!("unexpected reply: {:?}", other),
    }
}

/// Run this binary again as `start --foreground` in a new session, logging to daemon.log,
/// and return once it answers; a daemon already running counts as started
/// once enabled, systemd starts it instead
async fn start(resources: Option<PathBuf>, qualify_every: Option<TimeDelta>) -> anyhow::Result<()> {
    if let Some(info) = daemon_info().await? {
        println!("already running (pid {})", info.pid);
        return Ok(());
    }
    refuse_flags_under_systemd(&resources, &qualify_every)?;
    if unit_path().exists() {
        run("systemctl", &["--user", "start", "roster"])?;
        let info = wait_for_daemon(None, JOURNAL).await?;
        println!("started (pid {}), log `{}`", info.pid, JOURNAL);
        return Ok(());
    }

    let log_path = daemon_log_path();
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path)
        .with_context(|| format!("failed to open {}", log_path.display()))?;

    let mut command = std::process::Command::new(std::env::current_exe()?);
    command.args(["start", "--foreground"]);
    if let Some(path) = &resources {
        command.arg("--resources").arg(path);
    }
    if let Some(every) = qualify_every {
        command.arg("--qualify-every").arg(format!("{}s", every.num_seconds()));
    }
    if std::env::var_os("RUST_LOG").is_none() {
        command.env("RUST_LOG", "info"); // node and shutdown events belong in the log
    }
    command.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);

    // setsid() runs in the child after fork before exec
    // a new session has no controlling terminal, so closing the shell or ssh session doesn't stop it
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command.spawn().context("failed to start the daemon")?;

    let log = log_path.display().to_string();
    let info = wait_for_daemon(Some(child), &log).await?;
    println!("started (pid {}), log {}", info.pid, log);
    Ok(())
}

/// Under systemd the daemon starts as its unit says, so `start` and `restart` flags can't apply
fn refuse_flags_under_systemd(resources: &Option<PathBuf>, qualify_every: &Option<TimeDelta>) -> anyhow::Result<()> {
    if !unit_path().exists() {
        return Ok(());
    }
    if resources.is_some() {
        bail!("the daemon runs under systemd; change its inventory with `roster enable --resources FILE`");
    }
    if qualify_every.is_some() {
        bail!("the daemon runs under systemd, which starts it without --qualify-every; `roster disable` first");
    }
    Ok(())
}

/// Where a daemon run by systemd logs
const JOURNAL: &str = "journalctl --user -u roster";

/// Wait until the daemon answers; `child` is the process `start` spawned, to notice it exit early
async fn wait_for_daemon(mut child: Option<std::process::Child>, log: &str) -> anyhow::Result<NodeInfo> {
    // a controller first opens a tunnel to each node, up to 10 s each
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(info) = daemon_info().await? {
            return Ok(info);
        }
        if let Some(child) = child.as_mut() {
            if let Some(status) = child.try_wait()? {
                bail!("daemon exited ({}), see {}", status, log);
            }
        }
        if Instant::now() >= deadline {
            bail!("daemon did not answer within 60 s, see {}", log);
        }
        sleep(Duration::from_millis(100)).await;
    }
}

/// Run the daemon as a systemd user service, with linger so it starts at boot and survives logout;
/// replaces a daemon started by `roster start`; without --resources an existing unit is kept,
/// so `node add` never changes a node's declared inventory
async fn enable(resources: Option<PathBuf>) -> anyhow::Result<()> {
    // enabling linger takes polkit, which servers often lack, so only ask when it is off
    if !linger_enabled() {
        run("loginctl", &["enable-linger"])
            .context("run `sudo loginctl enable-linger $USER` once, then `roster enable` again")?;
    }

    let path = unit_path();
    let enabled = path.exists();
    if !enabled && daemon_info().await?.is_some() {
        stop(false).await?; // started by `roster start`; refuses while it runs jobs
    }
    if !enabled || resources.is_some() {
        let unit = unit_file(resources)?;
        if std::fs::read_to_string(&path).ok().as_deref() != Some(unit.as_str()) {
            std::fs::create_dir_all(path.parent().expect("unit path has a parent"))?;
            std::fs::write(&path, unit)?;
            run("systemctl", &["--user", "daemon-reload"])?;
            if enabled {
                println!("unit updated, run `roster restart` to apply");
            }
        }
    }
    run("systemctl", &["--user", "enable", "--now", "roster"])?;

    let info = wait_for_daemon(None, JOURNAL).await?;
    println!("enabled, running (pid {}), log `{}`", info.pid, JOURNAL);
    Ok(())
}

/// The unit `enable` writes; KillMode=process so stopping the daemon leaves its jobs running, as `roster stop` does
fn unit_file(resources: Option<PathBuf>) -> anyhow::Result<String> {
    let mut exec = format!("\"{}\" start --foreground", std::env::current_exe()?.display());
    if let Some(path) = resources {
        let path = std::fs::canonicalize(&path).with_context(|| format!("no resources file {}", path.display()))?;
        exec.push_str(&format!(" --resources \"{}\"", path.display()));
    }
    Ok(format!("[Unit]\nDescription=roster daemon\n\n\
                [Service]\nExecStart={}\nEnvironment=RUST_LOG=info\nKillMode=process\nRestart=on-failure\n\n\
                [Install]\nWantedBy=default.target\n", exec))
}

/// Undo `enable`: stop the daemon and remove its unit; linger stays, other user services may need it
async fn disable(force: bool) -> anyhow::Result<()> {
    if !unit_path().exists() {
        println!("not enabled");
        return Ok(());
    }
    stop(force).await?;
    run("systemctl", &["--user", "disable", "roster"])?;
    std::fs::remove_file(unit_path())?;
    run("systemctl", &["--user", "daemon-reload"])?;
    println!("disabled");
    Ok(())
}

/// A period such as 90s, 10m, 24h or 7d: a whole number above zero and one unit
fn parse_period(text: &str) -> Result<TimeDelta, String> {
    let invalid = || format!("'{}' is not a period such as 90s, 10m, 24h or 7d", text);
    let (number, unit_seconds) = [("s", 1), ("m", 60), ("h", 3600), ("d", 86400)].into_iter()
        .find_map(|(unit, seconds)| text.strip_suffix(unit).map(|number| (number, seconds)))
        .ok_or_else(invalid)?;
    number.parse::<i64>().ok()
        .filter(|number| *number > 0)
        .and_then(|number| number.checked_mul(unit_seconds))
        .and_then(TimeDelta::try_seconds)
        .ok_or_else(invalid)
}

/// logind keeps a file per user whose services run without a login
fn linger_enabled() -> bool {
    std::env::var("USER").is_ok_and(|user| Path::new("/var/lib/systemd/linger").join(user).exists())
}

/// Run a command to completion, failing with its error output
fn run(program: &str, args: &[&str]) -> anyhow::Result<()> {
    let output = std::process::Command::new(program).args(args).output()
        .with_context(|| format!("failed to run {}", program))?;
    if !output.status.success() {
        bail!("`{} {}` failed: {}", program, args.join(" "), String::from_utf8_lossy(&output.stderr).trim());
    }
    Ok(())
}

/// SIGTERM the daemon and wait for it to exit; refuse while it runs jobs unless forced,
/// since nothing tracks them after the stop (no journal yet)
async fn stop(force: bool) -> anyhow::Result<()> {
    let Some(info) = daemon_info().await? else {
        println!("not running");
        return Ok(());
    };
    if info.running_jobs > 0 && !info.jobs_survive_restart && !force {
        bail!("{} jobs are running and would keep running untracked; wait for them or use --force",
              info.running_jobs);
    }
    if unit_path().exists() {
        run("systemctl", &["--user", "stop", "roster"])?; // returns once the daemon has exited
        println!("stopped (pid {})", info.pid);
        return Ok(());
    }

    let pid = Pid::from_raw(info.pid as i32);
    kill(pid, Signal::SIGTERM).context("failed to signal the daemon")?;

    // kill(pid, 0) checks the process still exists, no signal sent
    let deadline = Instant::now() + Duration::from_secs(10);
    while kill(pid, None).is_ok() {
        if Instant::now() >= deadline {
            bail!("daemon (pid {}) still running 10 s after SIGTERM", info.pid);
        }
        sleep(Duration::from_millis(100)).await;
    }
    println!("stopped (pid {})", info.pid);
    Ok(())
}

fn status_cell(value: &str) -> String {
    value.replace(char::is_control, "?")
}

/// Pad or shorten to terminal columns without splitting a grapheme.
fn column(value: &str, width: usize) -> String {
    let cells = value.width();
    if cells <= width {
        return format!("{value}{}", " ".repeat(width - cells));
    }
    if width == 0 {
        return String::new();
    }

    let mut left = width - 1; // reserve the ellipsis
    let mut text = String::new();
    for part in value.graphemes(true) {
        let n = part.width();
        if n > left { break; }
        text.push_str(part);
        left -= n;
    }
    format!("{text}…{}", " ".repeat(left))
}

fn stdout_columns() -> Option<usize> {
    if !std::io::stdout().is_terminal() {
        return None;
    }
    let mut size = libc::winsize { ws_row: 0, ws_col: 0, ws_xpixel: 0, ws_ypixel: 0 };
    // SAFETY: TIOCGWINSZ writes a winsize to this live, exclusively borrowed value.
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut size) };
    Some(if rc == 0 && size.ws_col > 0 { usize::from(size.ws_col) } else { 80 })
}

fn write_placement(out: &mut impl std::io::Write, node: &str, gpu: &str, limit: usize) -> std::io::Result<()> {
    let line = format!("  NODE  {node}  GPU  {gpu}");
    if line.width() <= limit {
        return writeln!(out, "{line}");
    }

    let room = limit.saturating_sub(8);
    writeln!(out, "  NODE  {}", column(node, node.width().min(room)).trim_end())?;
    let mut line = String::from("  GPU   ");
    for token in gpu.split_inclusive(',') {
        if line.len() > 8 && line.len() + token.len() > limit {
            writeln!(out, "{line}")?;
            line = "        ".into();
        }
        line.push_str(token);
    }
    writeln!(out, "{line}")
}

fn run_label(run: &RunSummary) -> &str {
    if run.cancel_requested_at.is_some() && run.jobs.iter().any(|job| {
        JobState::from_str(&job.state).is_some_and(|state| !state.is_terminal())
    }) {
        "Cancelling"
    } else {
        &run.status
    }
}

fn write_runs(mut out: impl std::io::Write, runs: Vec<RunSummary>, columns: Option<usize>) -> std::io::Result<()> {
    if runs.is_empty() {
        return writeln!(out, "No runs yet.");
    }

    let mut rows = vec![["SeqID".into(), "NAME".into(), "STATE".into(), "NODE".into(), "GPU".into(), "UUID".into()]];
    for run in runs {
        let id = run.seq_id.map_or_else(|| "-".into(), |n| n.to_string());
        rows.push([id, status_cell(&run.workflow_name), status_cell(run_label(&run)), "-".into(), "-".into(), run.run_id]);

        let count = run.jobs.len();
        for (i, job) in run.jobs.into_iter().enumerate() {
            let branch = if i + 1 == count { "└─" } else { "├─" };
            let id = match (run.seq_id, job.position) {
                (Some(n), Some(pos)) => format!("{branch} {n}/{pos}"),
                _ => format!("{branch} -"),
            };
            let expect_placement = job.execution_recorded || matches!(job.state.as_str(), "Running" | "Succeeded")
                || job.node.is_some() || job.gpu_indices.is_some();
            let missing = if expect_placement { "?" } else { "-" };
            let node = status_cell(job.node.as_deref().unwrap_or(missing));
            let gpu = match job.gpu_indices.as_deref() {
                None => missing.into(),
                Some([]) => "-".into(),
                Some(ids) => ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
            };
            let uuid = job.job_uuid
                .filter(|s| s.len() == uuid::fmt::Hyphenated::LENGTH && uuid::Uuid::try_parse(s).is_ok())
                .unwrap_or_else(|| "-".into());
            rows.push([id, status_cell(&job.job_id), status_cell(&job.state), node, gpu, uuid]);
        }
    }

    let limit = columns.unwrap_or(usize::MAX);
    let mut widths: [usize; 6] = std::array::from_fn(|i| rows.iter().map(|r| r[i].width()).max().unwrap());
    let names = widths[1];
    widths[1] = names.min(8);
    let mut visible = 0;
    // Try all columns, then move UUID below, then move NODE and GPU too.
    for count in [6, 5, 3] {
        let needed = widths[..count].iter().sum::<usize>() + 2 * (count - 1);
        if needed <= limit {
            widths[1] = names.min(widths[1] + (limit - needed));
            visible = count;
            break;
        }
    }

    for (i, row) in rows.into_iter().enumerate() {
        let [id, name, state, node, gpu, uuid] = &row;
        if visible == 0 {
            if i == 0 { continue; }
            writeln!(out, "{id}\n{state}\n{}", column(name, name.width().min(limit)).trim_end())?;
        } else {
            let cells: Vec<_> = (0..visible).map(|j| column(&row[j], widths[j])).collect();
            writeln!(out, "{}", cells.join("  ").trim_end())?;
        }
        if i == 0 { continue; }
        if visible < 6 && uuid != "-" {
            let label = if uuid.width() + 8 <= limit { "  UUID  " } else { "" };
            writeln!(out, "{label}{uuid}")?;
        }
        if visible < 5 && (node != "-" || gpu != "-") {
            write_placement(&mut out, node, gpu, limit)?;
        }
    }
    Ok(())
}

fn local_time(raw: &str) -> Option<DateTime<Local>> {
    DateTime::parse_from_rfc3339(raw).ok().map(|t| t.with_timezone(&Local))
}

fn status_time(at: Option<DateTime<Local>>, submitted: Option<DateTime<Local>>) -> String {
    let Some(t) = at else { return "Invalid".into() };
    if submitted.is_some_and(|s| s.date_naive() == t.date_naive() && s.offset() == t.offset()) {
        t.format("%H:%M:%S").to_string()
    } else {
        t.format("%Y-%m-%d %H:%M:%S %:z").to_string()
    }
}

fn elapsed(start: Option<DateTime<Local>>, end: Option<DateTime<Local>>) -> String {
    let Some((start, end)) = start.zip(end) else { return "Invalid".into() };
    if end < start { return "Invalid".into(); }
    let s = (end - start).num_seconds();
    if s == 0 && end > start { return "<1s".into(); }
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

fn job_fields(job: &JobDetail, submitted: Option<DateTime<Local>>, now: DateTime<Local>) -> Vec<String> {
    let mut fields = Vec::new();
    let start = job.started_at.as_deref().and_then(local_time);
    let end = job.ended_at.as_deref().and_then(local_time);
    if job.started_at.is_some() {
        fields.push(format!("Started {}", status_time(start, submitted)));
    } else if job.state == "Running" {
        fields.push("Started Missing".into());
    }
    if job.ended_at.is_some() {
        fields.push(format!("Ended {}", status_time(end, submitted)));
    }
    if job.started_at.is_some() {
        let duration = match (&job.ended_at, job.state.as_str()) {
            (Some(_), _) => elapsed(start, end),
            (None, "Running") => elapsed(start, Some(now)),
            (None, _) => "Missing".into(),
        };
        fields.push(format!("Elapsed {duration}"));
    }
    if let Some(code) = job.exit_code {
        fields.push(format!("Exit {code}"));
    }
    if let Some(reason) = job.reason.as_deref() {
        // The scheduler may have included the same code in the log excerpt.
        let text = match job.exit_code {
            Some(code) if reason == format!("exit {code}") => return fields,
            Some(code) => reason.strip_prefix(&format!("exit {code}: ")).unwrap_or(reason),
            None => reason,
        };
        fields.push(format!("Reason {}", status_cell(text)));
    }
    fields
}

/// Keep a label and its value together when possible. Never truncate a reason.
fn write_fields(out: &mut impl std::io::Write, fields: &[String], limit: usize) -> std::io::Result<()> {
    let mut line = String::new();
    for field in fields {
        if !line.is_empty() {
            if line.width() + 2 + field.width() > limit {
                writeln!(out, "{}", line.trim_end())?;
                line.clear();
            }
            line.push_str("  ");
        }
        if line.width() + field.width() <= limit {
            line.push_str(field);
            continue;
        }

        let mut used = line.width();
        for word in field.split_inclusive(' ') {
            if used > 2 && used + word.trim_end().width() > limit {
                writeln!(out, "{}", line.trim_end())?;
                line = "  ".into();
                used = 2;
            }
            for g in word.graphemes(true) {
                if used > 2 && used + g.width() > limit && g != " " {
                    writeln!(out, "{}", line.trim_end())?;
                    line = "  ".into();
                    used = 2;
                }
                line.push_str(g);
                used += g.width();
            }
        }
    }
    writeln!(out, "{}", line.trim_end())
}

fn write_run(mut out: impl std::io::Write, run: RunDetail, target: Option<(&str, &str)>,
             columns: Option<usize>, now: DateTime<Local>) -> anyhow::Result<()>
{
    // Select from the same snapshot as the parent. Never use the visible row number.
    let number = match target {
        Some((run, job)) if run.bytes().all(|b| b.is_ascii_digit()) && job.bytes().all(|b| b.is_ascii_digit()) => {
            Some(job.parse::<usize>().ok().filter(|n| *n > 0).context("invalid job number")?)
        }
        _ => None,
    };
    let visible = |position: Option<usize>, name: &str| match number {
        Some(n) => position == Some(n),
        None => target.is_none_or(|(_, job)| name == job),
    };
    if let Some((parent, job)) = target {
        match run.jobs.iter().filter(|j| visible(j.position, &j.job_id)).count() {
            1 => {}
            0 => bail!("job '{parent}/{job}' not found"),
            _ => bail!("ambiguous job '{parent}/{job}'"),
        }
    }
    let limit = columns.unwrap_or(usize::MAX);
    let submitted = local_time(&run.created_at);
    let stamp = if run.created_at.is_empty() { "Missing".into() } else { status_time(submitted, None) };
    let mut header = vec![format!("Submitted {stamp}")];
    // A failed or cancelled run can still have running siblings.
    let finished = !run.jobs.is_empty() && run.jobs.iter().all(|job| {
        JobState::from_str(&job.state).is_some_and(|state| state.is_terminal())
    });
    if !finished {
        header.push(format!("Viewed {}", status_time(Some(now), submitted)));
    }
    write_fields(&mut out, &header, limit)?;
    writeln!(out)?;

    let mut jobs = Vec::new();
    let mut notes = Vec::new();
    for job in run.jobs {
        let mut fields = if visible(job.position, &job.job_id) {
            job_fields(&job, submitted, now)
        } else {
            Vec::new()
        };
        if !fields.is_empty() {
            let id = match (run.seq_id, job.position) {
                (Some(n), Some(pos)) => format!("{n}/{pos}"),
                _ => status_cell(&job.job_id),
            };
            fields.insert(0, id);
            notes.push(fields);
        }
        jobs.push(roster::store::JobSummary {
            position: job.position, job_id: job.job_id, job_uuid: job.job_uuid, state: job.state,
            node: job.node, gpu_indices: job.gpu_indices,
            execution_recorded: job.started_at.is_some() || job.exit_code.is_some(),
        });
    }
    let mut summary = RunSummary {
        seq_id: run.seq_id, run_id: run.run_id, workflow_name: run.workflow_name, status: run.status,
        cancel_requested_at: run.cancel_requested_at, jobs,
    };
    if target.is_some() {
        // A sibling can keep the parent Cancelling after this job has ended.
        summary.status = run_label(&summary).to_owned();
        summary.jobs.retain(|job| visible(job.position, &job.job_id));
    }
    write_runs(&mut out, vec![summary], columns)?;
    if !notes.is_empty() { writeln!(out)?; }
    for fields in notes {
        write_fields(&mut out, &fields, limit)?;
    }
    Ok(())
}

fn print_info(info: &NodeInfo) {
    println!("roster {}, daemon pid {}, {} jobs running", info.version, info.pid, info.running_jobs);
    println!("socket  {}", info.socket);
    println!("cpu     {} cores", info.resources.cpu_cores);
    println!("memory  {} MB", info.resources.memory_mb);
    if info.resources.gpus.is_empty() {
        println!("gpu     none");
    }
    for gpu in &info.resources.gpus {
        let health = info.gpu_health.iter().find(|health| health.index == gpu.index);
        let quarantined = health.and_then(|health| health.quarantined.as_ref());
        let held = health.and_then(|health| health.held_by.as_ref());
        println!("gpu {:<3} {}, {} MB{}{}{}", gpu.index, gpu.name, gpu.vram_mb,
                 held.map(|holder| format!(", held by {}", holder)).unwrap_or_default(),
                 health.map(|health| health.to_string()).unwrap_or_default(),
                 quarantined.map(|reason| format!(", quarantined: {}", reason)).unwrap_or_default());
    }
}

/// Ask this machine's daemon for the nodes it places jobs on
async fn node_statuses() -> anyhow::Result<Vec<NodeStatus>> {
    let response = client::send(Request::Nodes).await
        .context("no daemon is running here, start it with `roster start`")?;
    match response {
        Response::Nodes { nodes } => Ok(nodes),
        other => bail!("unexpected reply: {:?}", other),
    }
}

async fn follow_log(id: String) -> anyhow::Result<()> {
    use std::io::Write;

    let mut offset = 0;
    loop {
        let request = Request::Follow { id: id.clone(), offset };
        let reply = tokio::time::timeout(Duration::from_secs(10), client::send(request)).await
            .context("log request timed out")??;
        match reply {
            Response::LogChunk { data, done } => {
                if data.is_empty() {
                    if done { return Ok(()); }
                    sleep(Duration::from_millis(500)).await;
                    continue;
                }
                let mut out = std::io::stdout().lock();
                if let Err(error) = out.write_all(&data).and_then(|_| out.flush()) {
                    if error.kind() == std::io::ErrorKind::BrokenPipe { return Ok(()); }
                    return Err(error.into());
                }
                offset += data.len() as u64;
            }
            Response::Error { message } => bail!("{message}"),
            other => bail!("unexpected log reply: {other:?}"),
        }
    }
}

async fn watch(node: Option<String>) -> anyhow::Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let mut path = socket_path();
    if let Some(name) = node {
        let target = node_statuses().await?.into_iter().find(|n| n.name == name)
            .with_context(|| format!("unknown node '{name}'"))?;
        if target.ssh.is_some() {
            path = roster::paths::node_socket_path(&name);
        }
    }
    let mut stream = UnixStream::connect(path).await?;
    let request = serde_json::to_string(&Request::Subscribe)?;
    stream.write_all(format!("{request}\n").as_bytes()).await?;
    let mut lines = BufReader::new(stream).lines();
    let width = stdout_columns().map_or(16, |cols| cols.saturating_sub(72).clamp(4, 24));
    loop {
        let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line()).await
            .context("no heartbeat for 5 seconds")??.context("watch disconnected")?;
        let jobs = match serde_json::from_str::<Response>(&line)? {
            Response::Snapshot { jobs, info } => {
                print_info(&info);
                println!("OBSERVED             STATE        {:<width$}  RUN UUID", "JOB");
                jobs
            }
            Response::Events { jobs } => jobs,
            Response::Heartbeat { .. } => continue,
            Response::Error { message } => bail!("{message}"),
            _ => bail!("unexpected watch reply"),
        };
        for job in jobs {
            println!("{}  {:<11}  {}  {}", Local::now().format("%Y-%m-%d %H:%M:%S"),
                     status_cell(&job.state), column(&status_cell(&job.job_id), width), status_cell(&job.run_id));
        }
    }
}

/// The daemon's nodes with their state; without a daemon, what nodes.yaml lists
async fn list_nodes(json: bool) -> anyhow::Result<()> {
    if json {
        println!("{}", serde_json::to_string(&node_statuses().await?)?);
        return Ok(());
    }
    if daemon_info().await?.is_none() {
        for config in node::load(&nodes_path())? {
            println!("{:<12} {:<20} daemon not running", config.name, config.ssh.as_deref().unwrap_or("-"));
        }
        return Ok(());
    }
    println!("{:<12} {:<20} {:<8} {:<12} {}", "NAME", "SSH", "RUNNING", "SINCE", "STATE");
    for status in node_statuses().await? {
        println!("{:<12} {:<20} {:<8} {:<12} {}", status.name, status.ssh.as_deref().unwrap_or("-"),
                 status.running_jobs, status.since.with_timezone(&Local).format("%m-%d %H:%M"), status.state);
    }
    Ok(())
}

fn print_node(status: &NodeStatus) {
    println!("node    {} ({})", status.name, status.ssh.as_deref().unwrap_or("this machine"));
    println!("state   {}, since {}", status.state, status.since.with_timezone(&Local).format("%Y-%m-%d %H:%M:%S"));
    let held = if status.online || status.running_jobs == 0 { "" } else { ", held until the node answers" };
    println!("jobs    {} running{}", status.running_jobs, held);
    println!("cpu     {}/{} cores free", status.free_cpu, status.total.cpu_cores);
    println!("memory  {}/{} MB free", status.free_memory_mb, status.total.memory_mb);
    if status.total.gpus.is_empty() {
        println!("gpu     none");
    }
    for (gpu, holder) in status.total.gpus.iter().zip(&status.holders) {
        let health = status.gpu_health.iter().find(|health| health.index == gpu.index);
        let blocked = match health {
            Some(health) => health.blocked(holder.as_ref()),
            None => Some("GPU health unavailable".into()),
        };
        let booked = holder.as_ref().map_or("free".to_string(), |holder| format!("held by {}", holder));
        println!("gpu {:<3} {}, {} MB, {}{}{}", gpu.index, gpu.name, gpu.vram_mb, booked,
                 health.map(|health| health.to_string()).unwrap_or_default(),
                 blocked.map(|reason| format!(", not handed out: {}", reason)).unwrap_or_default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_job_keeps_each_argument_literal() {
        let args = ["printf", "<%s>", "a b", "it's", "$HOME", "", "--flag"].map(String::from);
        let yaml = single_job(&args, Path::new("/"), false, 8000).unwrap();
        let spec = roster::workflow::spec::parse(&yaml).unwrap();
        let job = &spec.jobs[0];
        assert_eq!((job.resources.gpu, job.resources.vram_mb), (1, 8000));
        let output = std::process::Command::new("sh").args(["-c", &job.command]).output().unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"<a b><it's><$HOME><><--flag>");
        assert!(single_job(&args, Path::new("."), true, 0).is_err());
        assert!(Cli::try_parse_from(["roster", "run", "--cpu", "--vram-mb", "8", "--", "train"]).is_err());
    }

    #[test]
    fn node_queries_and_edits_are_mutually_exclusive() {
        for args in [vec!["roster", "watch"], vec!["roster", "watch", "gpu-a"]] {
            assert!(Cli::try_parse_from(args).is_ok());
        }
        let all = Cli::try_parse_from(["roster", "node"]).unwrap();
        assert!(matches!(all.command, Command::Node { name: None, command: None, .. }));
        let one = Cli::try_parse_from(["roster", "node", "--", "rm"]).unwrap();
        assert!(matches!(one.command, Command::Node { name: Some(n), command: None, .. } if n == "rm"));
        for action in ["add", "rm"] {
            assert!(Cli::try_parse_from(["roster", "node", action, "gpu-a"]).is_ok());
            assert!(Cli::try_parse_from(["roster", "node", "gpu-a", action, "gpu-b"]).is_err());
        }
    }

    #[test]
    fn columns_count_cells_and_keep_graphemes_whole() {
        assert_eq!(column("训练", 5), "训练 ");
        assert_eq!(column("训练集", 4), "训… ");
        assert_eq!(column("e\u{301}val", 2), "e\u{301}…");
        assert_eq!(column("👩‍🔬abc", 3), "👩‍🔬…");
        assert_eq!(column("x", 0), "");
    }

    #[test]
    fn run_overview_preserves_uuids_and_handles_older_daemons() {
        let mut out = Vec::new();
        write_runs(&mut out, vec![], None).unwrap();
        assert_eq!(out, b"No runs yet.\n");
        out.clear();

        let uuid = "abcd1234-1234-4abc-8123-0123456789ab";
        let run = RunSummary {
            seq_id: None, workflow_name: "train\nx".into(),
            status: "Succeeded".into(), run_id: uuid.into(), jobs: Vec::new(),
            cancel_requested_at: None,
        };
        write_runs(&mut out, vec![run], None).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), format!(
            "SeqID  NAME     STATE      NODE  GPU  UUID\n-      train?x  Succeeded  -     -    {uuid}\n"
        ));
    }

    #[test]
    fn cancelling_requires_a_request_and_unfinished_work() {
        let job = |id: &str, state: &str| roster::store::JobSummary {
            job_id: id.into(), job_uuid: None, state: state.into(), position: None, node: None, gpu_indices: None,
            execution_recorded: false,
        };
        let mut run = RunSummary {
            status: "Cancelled".into(),
            jobs: vec![job("train", "Running"), job("eval", "Cancelled")],
            ..Default::default()
        };
        assert_eq!(run_label(&run), "Cancelled");
        run.cancel_requested_at = Some("2026-12-31T12:00:00Z".into());
        for state in ["Pending", "Queued", "Running"] {
            run.jobs[0].state = state.into();
            assert_eq!(run_label(&run), "Cancelling");
        }
        run.jobs[0].state = "Cancelled".into();
        assert_eq!(run_label(&run), "Cancelled");
    }

    #[test]
    fn overview_uses_saved_positions_even_with_gaps() {
        use roster::store::JobSummary;

        let run = RunSummary {
            seq_id: Some(12), workflow_name: "train".into(),
            status: "Running".into(), run_id: "uuid".into(),
            cancel_requested_at: None,
            jobs: vec![
                JobSummary {
                    position: Some(2), job_id: "eval".into(), job_uuid: None, state: "Running".into(),
                    node: Some("gpu-a".into()), gpu_indices: Some(vec![0, 12]), execution_recorded: true,
                },
                JobSummary {
                    position: Some(3), job_id: "cpu".into(), job_uuid: None, state: "Running".into(),
                    node: Some("local".into()), gpu_indices: Some(vec![]), execution_recorded: true,
                },
                JobSummary {
                    position: Some(4), job_id: "legacy".into(), job_uuid: None, state: "Running".into(),
                    node: None, gpu_indices: None, execution_recorded: false,
                },
                JobSummary {
                    position: None, job_id: "old\njob".into(), job_uuid: None, state: "Pending".into(),
                    node: None, gpu_indices: None, execution_recorded: false,
                },
            ],
        };
        let past = RunSummary {
            seq_id: None, workflow_name: "past".into(),
            status: "Failed".into(), run_id: "older".into(),
            cancel_requested_at: None,
            jobs: vec![JobSummary {
                position: Some(1), job_id: "step".into(), job_uuid: None, state: "Failed".into(),
                node: None, gpu_indices: None, execution_recorded: false,
            }],
        };
        let mut out = Vec::new();
        write_runs(&mut out, vec![past, run], None).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), concat!(
            "SeqID    NAME     STATE    NODE   GPU   UUID\n",
            "-        past     Failed   -      -     older\n",
            "└─ -     step     Failed   -      -     -\n",
            "12       train    Running  -      -     uuid\n",
            "├─ 12/2  eval     Running  gpu-a  0,12  -\n",
            "├─ 12/3  cpu      Running  local  -     -\n",
            "├─ 12/4  legacy   Running  ?      ?     -\n",
            "└─ -     old?job  Pending  -      -     -\n",
        ));
    }

    #[test]
    fn narrow_status_keeps_ids_and_placement() {
        let uuid = "abcd1234-1234-4abc-8123-0123456789ab";
        let job_uuid = "90d6d753-67a6-42de-91b1-5b74fa24e76a";
        let run = || RunSummary {
            seq_id: Some(12), run_id: uuid.into(), workflow_name: "训练".repeat(10),
            status: "Running".into(),
            cancel_requested_at: None,
            jobs: vec![roster::store::JobSummary {
                position: Some(2), job_id: "train".into(), job_uuid: Some(job_uuid.into()), state: "Running".into(),
                node: Some("gpu-a".into()), gpu_indices: Some(vec![0, 12]), execution_recorded: true,
            }],
        };
        for width in [120, 80, 64, 40, 36, 32] {
            let mut out = Vec::new();
            write_runs(&mut out, vec![run()], Some(width)).unwrap();
            let text = String::from_utf8(out).unwrap();
            assert!(text.lines().all(|line| line.width() <= width || line == uuid || line == job_uuid));
            for field in [uuid, job_uuid, "12/2", "gpu-a", "0,12", "Running"] {
                assert!(text.contains(field), "{text}");
            }
        }

        let mut out = Vec::new();
        write_runs(&mut out, vec![run()], None).unwrap();
        assert!(String::from_utf8(out).unwrap().contains(&run().workflow_name));
    }

    #[test]
    fn only_running_jobs_count_time_until_now() {
        let raw = "2026-12-31T12:00:00Z";
        let start = local_time(raw).unwrap();
        let now = start + TimeDelta::seconds(90_061);
        let mut job = JobDetail { state: "Running".into(), started_at: Some(raw.into()), ..Default::default() };
        let fields = |job: &JobDetail| job_fields(job, Some(start), now);
        assert_eq!(fields(&job)[1], "Elapsed 25:01:01");
        assert!(status_time(Some(now), Some(start)).contains(' '));

        job.ended_at = Some("bad".into());
        assert_eq!(&fields(&job)[1..], ["Ended Invalid", "Elapsed Invalid"]);
        job.ended_at = None;
        job.state = "Failed".into();
        job.exit_code = Some(17);
        assert_eq!(&fields(&job)[1..], ["Elapsed Missing", "Exit 17"]);
        job.ended_at = Some("2026-12-31T11:59:59.999999Z".into());
        assert_eq!(fields(&job)[2], "Elapsed Invalid");
        job.ended_at = Some("2026-12-31T12:00:00.125Z".into());
        assert_eq!(fields(&job)[2], "Elapsed <1s");
        assert_eq!(elapsed(Some(start), Some(start)), "0:00:00");
        assert_eq!(elapsed(Some(start), Some(start + TimeDelta::seconds(1))), "0:00:01");
    }

    #[test]
    fn missing_start_is_expected_before_dispatch() {
        let now = local_time("2026-12-31T12:00:00Z").unwrap();
        let mut job = JobDetail { state: "Queued".into(), ..Default::default() };
        assert!(job_fields(&job, None, now).is_empty());
        job.state = "Running".into();
        assert_eq!(job_fields(&job, None, now), ["Started Missing"]);
    }

    #[test]
    fn selected_job_keeps_its_position_and_parent_state() {
        let show = |parent: &str, job: &str| {
            let run = RunDetail {
                seq_id: Some(7), status: "Cancelled".into(), cancel_requested_at: Some("saved".into()),
                jobs: vec![
                    JobDetail { position: Some(1), job_id: "train".into(), state: "Running".into(), ..Default::default() },
                    JobDetail { position: Some(2), job_id: "1".into(), state: "Succeeded".into(),
                        exit_code: Some(0), ..Default::default() },
                ],
                ..Default::default()
            };
            let mut out = Vec::new();
            let result = write_run(&mut out, run, Some((parent, job)), None, Local::now());
            if result.is_err() { assert!(out.is_empty()); }
            result.map(|_| String::from_utf8(out).unwrap())
        };
        let text = show("7", "2").unwrap();
        assert!(text.contains("Viewed") && text.contains("Cancelling"));
        assert!(text.contains("7/2") && text.contains("Exit 0") && !text.contains("7/1"));
        assert!(show("7", "1").unwrap().contains("train"));
        assert!(show("90d6d753-67a6-42de-91b1-5b74fa24e76a", "1").unwrap().contains("7/2"));
        assert!(show("7", "train").unwrap().contains("7/1"));
        for bad in ["0", "3", "18446744073709551616", "missing"] {
            assert!(show("7", bad).is_err());
        }
    }

    #[test]
    fn viewed_stays_until_every_job_has_ended() {
        let raw = "2026-12-31T12:00:00.125Z";
        let now = local_time(raw).unwrap();
        let header = |sibling: &str| {
            let run = RunDetail {
                status: "Failed".into(), created_at: raw.into(),
                jobs: vec![
                    JobDetail { state: "Failed".into(), ..Default::default() },
                    JobDetail { state: sibling.into(), ..Default::default() },
                ],
                ..Default::default()
            };
            let mut out = Vec::new();
            write_run(&mut out, run, None, None, now).unwrap();
            String::from_utf8(out).unwrap().lines().next().unwrap().to_owned()
        };
        let submitted = format!("Submitted {}", now.format("%Y-%m-%d %H:%M:%S %:z"));
        assert_eq!(header("Skipped"), submitted);
        for state in ["Running", "Queued", "Pending", "Unknown"] {
            assert_eq!(header(state), format!("{submitted}  Viewed {}", now.format("%H:%M:%S")));
        }
    }

    #[test]
    fn long_reasons_wrap_without_losing_words_or_splitting_graphemes() {
        let fields = ["1/2".into(), format!("Failed on gpu-a {}", "👩‍🔬".repeat(10))];
        let mut out = Vec::new();
        write_fields(&mut out, &fields, 18).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, format!("1/2\n  Failed on gpu-a\n  {}\n  👩‍🔬👩‍🔬\n", "👩‍🔬".repeat(8)));
    }

    #[test]
    fn run_details_use_the_same_positions_and_handle_missing_data() {
        let now = local_time("2026-12-31T12:00:00Z").unwrap();
        let run = RunDetail {
            seq_id: Some(7), run_id: "uuid".into(), workflow_name: "train".into(), status: "Failed".into(),
            jobs: vec![
                JobDetail { position: Some(2), job_id: "eval".into(), state: "Failed".into(),
                    exit_code: Some(17), reason: Some("exit 17: bad\ninput".into()), ..Default::default() },
                JobDetail { job_id: "old".into(), state: "Succeeded".into(), exit_code: Some(0), ..Default::default() },
            ],
            ..Default::default()
        };
        let mut out = Vec::new();
        write_run(&mut out, run, None, Some(40), now).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("Submitted Missing"));
        assert!(text.contains("├─ 7/2") && !text.contains("7/1"));
        assert!(text.ends_with("7/2  Exit 17  Reason bad?input\nold  Exit 0\n"));
        assert!(text.lines().all(|line| line.width() <= 40));
    }

    #[test]
    fn missing_placement_distinguishes_a_started_job_from_its_waiting_sibling() {
        let run = RunDetail {
            jobs: vec![
                JobDetail { job_id: "train".into(), state: "Cancelled".into(),
                    started_at: Some("2026-12-31T12:00:00Z".into()), ..Default::default() },
                JobDetail { job_id: "eval".into(), state: "Cancelled".into(), ..Default::default() },
                JobDetail { job_id: "probe".into(), state: "Failed".into(),
                    exit_code: Some(17), ..Default::default() },
            ],
            ..Default::default()
        };
        let mut out = Vec::new();
        write_run(&mut out, run, None, None, Local::now()).unwrap();
        let text = String::from_utf8(out).unwrap();
        let cells = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(cells.contains("train Cancelled ? ?"));
        assert!(cells.contains("eval Cancelled - -"));
        assert!(cells.contains("probe Failed ? ?"));
    }

    #[test]
    fn status_lists_or_selects_a_run() {
        let list = Cli::try_parse_from(["roster", "status"]).unwrap();
        assert!(matches!(list.command, Command::Status { id: None }));
        let one = Cli::try_parse_from(["roster", "status", "r"]).unwrap();
        assert!(matches!(one.command, Command::Status { id: Some(id) } if id == "r"));
        assert!(Cli::try_parse_from(["roster", "ps"]).is_err());
    }

    #[test]
    fn log_accepts_both_spellings() {
        for name in ["log", "logs"] {
            let cli = Cli::try_parse_from(["roster", name, "r/train"]).unwrap();
            assert!(matches!(cli.command, Command::Log { id, follow: false } if id == "r/train"));
            let cli = Cli::try_parse_from(["roster", name, "-f", "1/2"]).unwrap();
            assert!(matches!(cli.command, Command::Log { id, follow: true } if id == "1/2"));
        }
    }

    #[test]
    fn cancel_requires_the_full_run_uuid() {
        let id = "abcd1234-1234-4abc-8123-0123456789ab";
        let cli = Cli::try_parse_from(["roster", "cancel", &id.to_ascii_uppercase()]).unwrap();
        assert!(matches!(cli.command, Command::Cancel { id: parsed } if parsed == id));
        for invalid in ["1", "1/2", &id[..8], "12345678901234567890123456789012", "zzzz1234-1234-4abc-8123-0123456789ab"] {
            assert!(Cli::try_parse_from(["roster", "cancel", invalid]).is_err());
        }
    }

    #[test]
    fn a_period_is_a_whole_number_and_one_unit() {
        assert_eq!(parse_period("90s"), Ok(TimeDelta::seconds(90)));
        assert_eq!(parse_period("10m"), Ok(TimeDelta::minutes(10)));
        assert_eq!(parse_period("24h"), Ok(TimeDelta::hours(24)));
        assert_eq!(parse_period("7d"), Ok(TimeDelta::days(7)));
        for bad in ["", "10", "m", "0m", "-5m", "1.5h", "10 m", "10x", "99999999999999999d"] {
            assert!(parse_period(bad).is_err(), "{:?} parsed", bad);
        }
    }
}
