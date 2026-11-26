use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use futures::future::BoxFuture;
use drone_core::{ToolHandler, ToolOutput, ToolSource, ToolSpec};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

const MAX_OUTPUT_BYTES: usize = 64 * 1024;

pub struct BashTool {
    cwd: PathBuf,
    default_timeout: Duration,
}

impl BashTool {
    pub fn new(cwd: PathBuf, default_timeout: Duration) -> Self {
        Self {
            cwd,
            default_timeout,
        }
    }
}

fn truncate_output(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let half = max_bytes / 2;
    let mut head_end = half;
    while head_end > 0 && !s.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = s.len().saturating_sub(half);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n... [omitted {} bytes] ...\n{}",
        &s[..head_end],
        omitted,
        &s[tail_start..]
    )
}

impl ToolHandler for BashTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: if cfg!(windows) {
                "Execute a shell command via `cmd /C` in the working directory. Captures stdout, stderr, and exit code.".into()
            } else {
                "Execute a shell command via `bash -c` in the working directory. Captures stdout, stderr, and exit code.".into()
            },
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to run." },
                    "timeout_ms": { "type": "integer", "minimum": 100, "description": "Optional timeout in milliseconds (default 60000)." }
                },
                "required": ["command"]
            }),
        }
    }

    fn source(&self) -> ToolSource {
        ToolSource::Builtin
    }

    fn execute<'a>(
        &'a self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let Some(command) = input.get("command").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'command'");
            };
            let timeout = input
                .get("timeout_ms")
                .and_then(Value::as_u64)
                .map(Duration::from_millis)
                .unwrap_or(self.default_timeout);

            #[cfg(windows)]
            let mut cmd = {
                let mut c = Command::new("cmd");
                c.arg("/C").arg(command);
                c
            };
            #[cfg(not(windows))]
            let mut cmd = {
                let mut c = Command::new("bash");
                c.arg("-c").arg(command);
                c
            };
            cmd.current_dir(&self.cwd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => return ToolOutput::err(format!("failed to spawn shell: {e}")),
            };

            let mut stdout_pipe = child.stdout.take();
            let mut stderr_pipe = child.stderr.take();

            let stdout_task = tokio::spawn(async move {
                let mut buf = Vec::new();
                if let Some(ref mut p) = stdout_pipe {
                    let _ = p.read_to_end(&mut buf).await;
                }
                buf
            });
            let stderr_task = tokio::spawn(async move {
                let mut buf = Vec::new();
                if let Some(ref mut p) = stderr_pipe {
                    let _ = p.read_to_end(&mut buf).await;
                }
                buf
            });

            let status = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    return ToolOutput::err("command cancelled");
                }
                res = tokio::time::timeout(timeout, child.wait()) => {
                    match res {
                        Ok(Ok(st)) => st,
                        Ok(Err(e)) => return ToolOutput::err(format!("wait failed: {e}")),
                        Err(_) => {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            return ToolOutput::err(format!(
                                "command timed out after {}ms",
                                timeout.as_millis()
                            ));
                        }
                    }
                }
            };

            let stdout_bytes = stdout_task.await.unwrap_or_default();
            let stderr_bytes = stderr_task.await.unwrap_or_default();
            let stdout_str = String::from_utf8_lossy(&stdout_bytes);
            let stderr_str = String::from_utf8_lossy(&stderr_bytes);

            let mut combined = String::new();
            if !stdout_str.is_empty() {
                combined.push_str(&stdout_str);
            }
            if !stderr_str.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str("[stderr]\n");
                combined.push_str(&stderr_str);
            }

            let code = status.code().unwrap_or(-1);
            let body = truncate_output(&combined, MAX_OUTPUT_BYTES);
            let formatted = if body.is_empty() {
                format!("[exit code: {code}]")
            } else if body.ends_with('\n') {
                format!("{body}[exit code: {code}]")
            } else {
                format!("{body}\n[exit code: {code}]")
            };

            if status.success() {
                ToolOutput::ok(formatted)
            } else {
                ToolOutput::err(formatted)
            }
        })
    }
}
