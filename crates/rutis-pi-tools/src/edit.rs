use std::path::{Path, PathBuf};

use futures::future::BoxFuture;
use rutis_pi_core::{ToolHandler, ToolOutput, ToolSource, ToolSpec};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

pub struct EditTool {
    cwd: PathBuf,
}

impl EditTool {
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

impl ToolHandler for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Replace exact text in a UTF-8 file. By default old_text must match exactly once unless replace_all is true.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path (relative to cwd or absolute)." },
                    "old_text": { "type": "string", "description": "Exact substring to find." },
                    "new_text": { "type": "string", "description": "Replacement substring." },
                    "replace_all": { "type": "boolean", "description": "Replace all occurrences instead of requiring a single match (default false)." }
                },
                "required": ["path", "old_text", "new_text"]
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
            let Some(old_text) = input.get("old_text").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'old_text'");
            };
            let Some(new_text) = input.get("new_text").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'new_text'");
            };
            if old_text.is_empty() {
                return ToolOutput::err("'old_text' must not be empty");
            }
            let replace_all = input
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let full = self.resolve(raw_path);
            let current = match tokio::fs::read_to_string(&full).await {
                Ok(s) => s,
                Err(e) => return ToolOutput::err(format!("failed to read {}: {e}", full.display())),
            };

            let count = current.matches(old_text).count();
            if count == 0 {
                return ToolOutput::err(format!(
                    "'old_text' not found in {}",
                    full.display()
                ));
            }
            if count > 1 && !replace_all {
                return ToolOutput::err(format!(
                    "'old_text' matched {count} times in {}; provide more context or set replace_all=true",
                    full.display()
                ));
            }

            let updated = if replace_all {
                current.replace(old_text, new_text)
            } else {
                current.replacen(old_text, new_text, 1)
            };

            if let Err(e) = tokio::fs::write(&full, updated.as_bytes()).await {
                return ToolOutput::err(format!("failed to write {}: {e}", full.display()));
            }

            ToolOutput::ok(format!(
                "replaced {count} occurrence(s) in {}",
                full.display()
            ))
        })
    }
}
