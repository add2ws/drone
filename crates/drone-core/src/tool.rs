use std::sync::{Arc, RwLock};

use futures::future::BoxFuture;
use rutis::{Ctx, Plugin};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::types::{ToolOutput, ToolSpec};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSource {
    Builtin,
    Skill,
    Mcp { server: String },
    Custom(String),
}

impl std::fmt::Display for ToolSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolSource::Builtin => write!(f, "builtin"),
            ToolSource::Skill => write!(f, "skill"),
            ToolSource::Mcp { server } => write!(f, "mcp:{server}"),
            ToolSource::Custom(s) => write!(f, "{s}"),
        }
    }
}

pub trait ToolHandler: Send + Sync {
    fn spec(&self) -> ToolSpec;

    fn source(&self) -> ToolSource {
        ToolSource::Builtin
    }

    fn execute<'a>(
        &'a self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, ToolOutput>;
}

#[derive(Debug, Clone)]
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub source: ToolSource,
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: RwLock<Vec<(String, Arc<dyn ToolHandler>)>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a tool handler. Rejects empty/invalid names or duplicates.
    pub fn register(&self, handler: Arc<dyn ToolHandler>) -> Result<String, String> {
        let spec = handler.spec();
        let name = spec.name;
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!("invalid tool name: '{name}'"));
        }
        let mut guard = self.tools.write().expect("tool registry lock");
        if guard.iter().any(|(n, _)| n == &name) {
            return Err(format!("duplicate tool name: '{name}'"));
        }
        guard.push((name.clone(), handler));
        Ok(name)
    }

    /// Registers a tool and binds automatic unregistration to the plugin's `Ctx` lifecycle.
    pub fn register_scoped(
        self: &Arc<Self>,
        ctx: &Ctx,
        handler: Arc<dyn ToolHandler>,
    ) -> rutis::Result<String> {
        let name = self.register(handler).map_err(|msg| {
            rutis::Error::from(rutis::host::ErrorKind::Validation { issues: vec![msg] })
        })?;
        let reg = Arc::clone(self);
        let name_for_drop = name.clone();
        ctx.effect(move || async move {
            reg.unregister(&name_for_drop);
            Ok(())
        })?;
        Ok(name)
    }

    pub fn unregister(&self, name: &str) -> bool {
        let mut guard = self.tools.write().expect("tool registry lock");
        if let Some(pos) = guard.iter().position(|(n, _)| n == name) {
            guard.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn ToolHandler>> {
        let guard = self.tools.read().expect("tool registry lock");
        guard
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, h)| Arc::clone(h))
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        let guard = self.tools.read().expect("tool registry lock");
        guard.iter().map(|(_, h)| h.spec()).collect()
    }

    pub fn list_info(&self) -> Vec<ToolInfo> {
        let guard = self.tools.read().expect("tool registry lock");
        guard
            .iter()
            .map(|(_, h)| {
                let spec = h.spec();
                ToolInfo {
                    name: spec.name,
                    description: spec.description,
                    source: h.source(),
                }
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.tools.read().expect("tool registry lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Plugin providing the shared `Arc<ToolRegistry>` service.
pub struct ToolRegistryPlugin;

impl Plugin for ToolRegistryPlugin {
    type Deps = ();

    async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
        ctx.provide(ToolRegistry::new())?;
        Ok(())
    }
}
