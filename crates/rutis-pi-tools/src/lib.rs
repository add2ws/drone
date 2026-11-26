//! rutis-pi-tools: Pi-style minimal 4 builtin coding tools (read, write, edit, bash).

mod bash;
mod edit;
mod read;
mod write;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rutis::{Ctx, Plugin};
use rutis_pi_core::ToolRegistry;

pub use bash::BashTool;
pub use edit::EditTool;
pub use read::ReadTool;
pub use write::WriteTool;

#[derive(Debug, Clone)]
pub struct ToolsConfig {
    pub cwd: PathBuf,
    pub bash_timeout: Duration,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            bash_timeout: Duration::from_secs(60),
        }
    }
}

pub struct BuiltinToolsPlugin {
    config: ToolsConfig,
}

impl BuiltinToolsPlugin {
    pub fn new(config: ToolsConfig) -> Self {
        Self { config }
    }
}

impl Plugin for BuiltinToolsPlugin {
    type Deps = Arc<ToolRegistry>;

    async fn apply(&self, ctx: &Ctx, reg: Arc<ToolRegistry>) -> rutis::Result {
        reg.register_scoped(ctx, Arc::new(ReadTool::new(self.config.cwd.clone())))?;
        reg.register_scoped(ctx, Arc::new(WriteTool::new(self.config.cwd.clone())))?;
        reg.register_scoped(ctx, Arc::new(EditTool::new(self.config.cwd.clone())))?;
        reg.register_scoped(
            ctx,
            Arc::new(BashTool::new(
                self.config.cwd.clone(),
                self.config.bash_timeout,
            )),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rutis::host::CtxHost;
    use rutis_pi_core::ToolRegistryPlugin;
    use serde_json::json;
    use tempfile::tempdir;
    use tokio_util::sync::CancellationToken;

    use super::*;

    #[tokio::test]
    async fn builtin_tools_crud_bash_and_dispose() {
        let dir = tempdir().unwrap();
        let root = Ctx::root().unwrap();
        let t = Duration::from_secs(5);
        root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
        let tools_fiber = root.plugin(BuiltinToolsPlugin::new(ToolsConfig {
            cwd: dir.path().to_path_buf(),
            bash_timeout: Duration::from_secs(5),
        }));
        tools_fiber.running(t).await.unwrap();

        let reg = root.get::<ToolRegistry>().unwrap();
        assert_eq!(reg.len(), 4);

        let cancel = CancellationToken::new();
        let w = reg.get("write").unwrap();
        let out = w
            .execute(
                json!({"path": "sub/demo.txt", "content": "line1\nline2\nline3\n"}),
                cancel.clone(),
            )
            .await;
        assert!(out.ok, "{}", out.content);

        let r = reg.get("read").unwrap();
        let out = r
            .execute(
                json!({"path": "sub/demo.txt", "offset": 2, "limit": 1}),
                cancel.clone(),
            )
            .await;
        assert!(out.ok && out.content.contains("2: line2"), "{}", out.content);

        let e = reg.get("edit").unwrap();
        let out = e
            .execute(
                json!({"path": "sub/demo.txt", "old_text": "line2", "new_text": "LINE_TWO"}),
                cancel.clone(),
            )
            .await;
        assert!(out.ok, "{}", out.content);

        let b = reg.get("bash").unwrap();
        let out = b
            .execute(json!({"command": "cat sub/demo.txt"}), cancel.clone())
            .await;
        assert!(out.ok && out.content.contains("LINE_TWO"), "{}", out.content);

        let timeout_out = b
            .execute(json!({"command": "sleep 5", "timeout_ms": 150}), cancel)
            .await;
        assert!(!timeout_out.ok && timeout_out.content.contains("timed out"));

        tools_fiber.dispose().await.unwrap();
        assert_eq!(reg.len(), 0);
        root.shutdown().await.unwrap();
    }
}
