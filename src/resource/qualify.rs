//! `roster qualify`: test one card and report the result to this machine's daemon; the controller
//! runs it as an internal job that holds the whole card, so no job lands on the card meanwhile

use std::process::Command;

use serde::{Deserialize, Serialize};

use self::TestResult::{Failed, Passed, Unknown};
use crate::ipc::client;
use crate::ipc::protocol::{Request, Response};
use crate::resource::cuda;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TestResult {
    Passed(String),
    Failed(String),
    Unknown(String),
}

/// Report the outcome before exiting. Only a completed, passing test exits successfully.
pub async fn run(index: u32, uuid: Option<String>, retest: bool) -> anyhow::Result<()> {
    let result = test(index, uuid.as_deref(), retest);
    match client::send(Request::GpuQualified { index, result: result.clone() }).await? {
        Response::Recorded => {}
        other => anyhow::bail!("unexpected reply: {:?}", other),
    }
    match result {
        Passed(reason) => println!("GPU {} qualified: {}", index, reason),
        Failed(reason) => anyhow::bail!("GPU {} failed qualification: {}", index, reason),
        Unknown(reason) => anyhow::bail!("GPU {} qualification result unknown: {}", index, reason),
    }
    Ok(())
}

/// DCGM is optional when absent. If installed, it must confirm the selected GPU.
fn test(index: u32, uuid: Option<&str>, retest: bool) -> TestResult {
    let kernel = match cuda::kernel_test() {
        Some(Ok(())) => true,
        Some(Err(reason)) => return Failed(format!("kernel test: {}", reason)),
        None => false,
    };
    let discovery = match Command::new("dcgmi").args(["discovery", "-l"]).output() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return if kernel { Passed("kernel test passed".into()) } else { Unknown("no test available here".into()) };
        }
        Err(error) => return Unknown(format!("dcgmi discovery: {}", error)),
        Ok(out) if !out.status.success() => return Unknown(format!("dcgmi discovery exited with {}", out.status)),
        Ok(out) => out,
    };
    let id = match uuid {
        Some(uuid) => match discovery_id(&String::from_utf8_lossy(&discovery.stdout), uuid) {
            Some(id) => id,
            None => return Unknown(format!("DCGM did not list {}", uuid)),
        },
        None => index,
    };
    let level = if retest { 2 } else { 1 };
    match dcgm_diag(id, level) {
        Passed(reason) if kernel => Passed(format!("kernel test and {}", reason)),
        result => result,
    }
}

/// In the discovery table a card's id opens its first row and its UUID follows a few rows below
fn discovery_id(table: &str, uuid: &str) -> Option<u32> {
    let mut current = None;
    for line in table.lines() {
        let first = line.trim().trim_start_matches('|').split('|').next().unwrap_or("").trim();
        if let Ok(id) = first.parse() {
            current = Some(id);
        }
        if line.split_ascii_whitespace().any(|field| field == uuid) {
            return current;
        }
    }
    None
}

/// A failed test takes precedence even when another test passed.
fn dcgm_diag(id: u32, level: u8) -> TestResult {
    let output = match Command::new("dcgmi")
        .args(["diag", "-r", &level.to_string(), "-i", &id.to_string(), "-j"])
        .output()
    {
        Ok(output) => output,
        Err(error) => return Unknown(format!("dcgmi diag: {}", error)),
    };
    let report = match serde_json::from_slice(&output.stdout) {
        Ok(report) => report,
        Err(error) => return Unknown(format!("invalid DCGM report: {}", error)),
    };
    let (passed, failed) = dcgm_tests(&report, id);
    if !failed.is_empty() {
        return Failed(format!("DCGM level {} failed: {}", level, failed.join(", ")));
    }
    if !output.status.success() {
        return Unknown(format!("DCGM level {} exited with {}", level, output.status));
    }
    if !passed {
        return Unknown(format!("no passing DCGM test for GPU {}", id));
    }
    Passed(format!("DCGM level {} passed", level))
}

/// Accept passes only from result rows for this GPU. Keep failures anywhere in the report.
fn dcgm_tests(report: &serde_json::Value, id: u32) -> (bool, Vec<String>) {
    fn walk(value: &serde_json::Value, name: Option<&str>, id: u32, passed: &mut bool, failed: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(object) => {
                let name = object.get("name").and_then(|name| name.as_str()).or(name);
                if let Some(results) = value["results"].as_array() {
                    *passed |= results.iter().any(|row| {
                        let target = match row.get("entity_group") {
                            Some(group) => group == "GPU" && row["entity_id"] == id,
                            None => row["gpu_id"] == id || row["gpu_id"].as_str().and_then(|s| s.parse().ok()) == Some(id),
                        };
                        target && row["status"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("pass"))
                    });
                }
                let status = object.get("status").and_then(|status| status.as_str());
                if status.is_some_and(|status| status.eq_ignore_ascii_case("fail")) {
                    let name = name.unwrap_or("unnamed test").to_string();
                    if !failed.contains(&name) {
                        failed.push(name);
                    }
                }
                object.values().for_each(|child| walk(child, name, id, passed, failed));
            }
            serde_json::Value::Array(items) => items.iter().for_each(|child| walk(child, name, id, passed, failed)),
            _ => {}
        }
    }
    let mut passed = false;
    let mut failed = Vec::new();
    walk(report, None, id, &mut passed, &mut failed);
    (passed, failed)
}

// tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_finds_the_id_above_the_uuid() {
        let table = "\
2 GPUs found.
+--------+----------------------------------------------------------------------+
| GPU ID | Device Information                                                   |
+--------+----------------------------------------------------------------------+
| 0      | Name: NVIDIA A100-SXM4-80GB                                          |
|        | PCI Bus ID: 00000000:07:00.0                                         |
|        | Device UUID: GPU-aaaa                                                |
+--------+----------------------------------------------------------------------+
| 1      | Name: NVIDIA A100-SXM4-80GB                                          |
|        | PCI Bus ID: 00000000:0F:00.0                                         |
|        | Device UUID: GPU-bbbb                                                |
+--------+----------------------------------------------------------------------+";
        assert_eq!(discovery_id(table, "GPU-bbbb"), Some(1));
        assert_eq!(discovery_id(table, "GPU-cccc"), None);
        assert_eq!(discovery_id(table, "GPU-bbb"), None);
    }

    #[test]
    fn failed_tests_are_named_whatever_the_layout() {
        let report: serde_json::Value = serde_json::from_str(r#"{"DCGM GPU Diagnostic": {"test_categories": [
            {"category": "Deployment", "tests": [{"name": "Denylist", "results": [{"gpu_id": "0", "status": "Pass"}]}]},
            {"category": "Hardware", "tests": [
                {"name": "Memory", "results": [{"gpu_id": "0", "status": "Fail", "info": "ECC errors"}]},
                {"name": "Diagnostic", "results": [{"gpu_id": "0", "status": "Skip"}]}]}]}}"#).unwrap();
        let (passed, failed) = dcgm_tests(&report, 0);
        assert!(passed);
        assert_eq!(failed, vec!["Memory"]);
        assert!(!dcgm_tests(&report, 1).0);
    }

    #[test]
    fn only_a_pass_for_the_target_gpu_counts() {
        let report = serde_json::json!({
            "test_summary": {"gpu_id": 0, "status": "Pass"},
            "results": [
                {"entity_group": "GPU", "entity_id": 1, "status": "Pass"},
                {"entity_group": "CPU", "entity_id": 0, "status": "Pass"},
                {"gpu_id": "0", "status": "Skip"}
            ]
        });
        assert_eq!(dcgm_tests(&report, 0), (false, vec![]));
        assert_eq!(dcgm_tests(&report, 1), (true, vec![]));
    }

    #[test]
    fn a_failed_summary_vetoes_a_passing_row() {
        let report = serde_json::json!({
            "name": "Memory", "test_summary": {"status": "Fail"},
            "results": [{"gpu_id": 0, "status": "Pass"}]
        });
        assert_eq!(dcgm_tests(&report, 0), (true, vec!["Memory".into()]));
    }
}
