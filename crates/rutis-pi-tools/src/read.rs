use std::path::{Path, PathBuf};

use futures::future::BoxFuture;
use rutis_pi_core::{ToolHandler, ToolOutput, ToolSource, ToolSpec};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const MAX_READ_BYTES: usize = 64 * 1024;

pub struct ReadTool {
    cwd: PathBuf,
}

impl ReadTool {
    pub fn new(cwd: PathBuf) -> Self {
        Self { cwd }
    }

    fn resolve(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        }
    }
}

impl ToolHandler for ReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a UTF-8 text file with 1-based line numbers. Use offset and limit for large files.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path (relative to cwd or absolute)." },
                    "offset": { "type": "integer", "minimum": 1, "description": "1-based starting line number (default 1)." },
                    "limit": { "type": "integer", "minimum": 1, "description": "Maximum number of lines to return (default 200)." }
                },
                "required": ["path"]
            }),
        }
    }

    fn source(&self) -> ToolSource {
        ToolSource::Builtin
    }

    fn execute<'a>(
        &'a self,
        input: Value,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let Some(raw_path) = input.get("path").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'path'");
            };
            let offset = input
                .get("offset")
                .and_then(Value::as_u64)
                .map(|v| v.max(1) as usize)
                .unwrap_or(1);
            let limit = input
                .get("limit")
                .and_then(Value::as_u64)
                .map(|v| v.max(1) as usize)
                .unwrap_or(200);

            let full = self.resolve(raw_path);
            let bytes = match tokio::fs::read(&full).await {
                Ok(b) => b,
                Err(e) => return ToolOutput::err(format!("failed to read {}: {e}", full.display())),
            };

            if bytes.iter().take(8192).any(|&b| b == 0) {
                return ToolOutput::err(format!(
                    "{} appears to be a binary file ({} bytes)",
                    full.display(),
                    bytes.len()
                ));
            }

            let text = match String::from_utf8(bytes) {
                Ok(t) => t,
                Err(_) => {
                    return ToolOutput::err(format!(
                        "{} is not valid UTF-8 text",
                        full.display()
                    ));
                }
            };

            let lines: Vec<&str> = text.lines().collect();
            let total = lines.len();
            if total == 0 {
                return ToolOutput::ok(format!("(empty file: {})", full.display()));
            }
            if offset > total {
                return ToolOutput::err(format!(
                    "offset {offset} exceeds file length ({total} lines)"
                ));
            }

            let start_idx = offset - 1;
            let end_idx = (start_idx + limit).min(total);
            let mut out = String::new();
            let mut truncated_bytes = false;

            for (i, line) in lines[start_idx..end_idx].iter().enumerate() {
                let formatted = format!("{}: {}\n", start_idx + i + 1, line);
                if out.len() + formatted.len() > MAX_READ_BYTES {
                    truncated_bytes = true;
                    break;
                }
                out.push_str(&formatted);
            }

            if truncated_bytes {
                out.push_str(&format!(
                    "\n[truncated at {} bytes; total lines: {}]",
                    MAX_READ_BYTES, total
                ));
            } else if end_idx < total {
                out.push_str(&format!(
                    "\n[showing lines {}-{} of {}; use offset={} to continue]",
                    offset,
                    end_idx,
                    total,
                    end_idx + 1
                ));
            } else {
                out.push_str(&format!("\n[end of file, {} lines]", total));
            }

            ToolOutput::ok(out)
        })
    }
}
