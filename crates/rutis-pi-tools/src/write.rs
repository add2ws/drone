use std::path::{Path, PathBuf};

use futures::future::BoxFuture;
use rutis_pi_core::{ToolHandler, ToolOutput, ToolSource, ToolSpec};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

pub struct WriteTool {
    cwd: PathBuf,
}

impl WriteTool {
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

impl ToolHandler for WriteTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".into(),
            description: "Create or overwrite a UTF-8 text file, automatically creating parent directories.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path (relative to cwd or absolute)." },
                    "content": { "type": "string", "description": "Full UTF-8 file content to write." }
                },
                "required": ["path", "content"]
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
            let Some(content) = input.get("content").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'content'");
            };

            let full = self.resolve(raw_path);
            if let Some(parent) = full.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = tokio::fs::create_dir_all(parent).await {
                        return ToolOutput::err(format!(
                            "failed to create parent dir {}: {e}",
                            parent.display()
                        ));
                    }
                }
            }

            if let Err(e) = tokio::fs::write(&full, content.as_bytes()).await {
                return ToolOutput::err(format!("failed to write {}: {e}", full.display()));
            }

            let lines = content.lines().count();
            ToolOutput::ok(format!(
                "wrote {} bytes ({} lines) to {}",
                content.len(),
                lines,
                full.display()
            ))
        })
    }
}
