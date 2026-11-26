//! rutis-pi-mcp: MCP client plugin built on the official `rmcp` SDK.
//!
//! Supports:
//! - `stdio` transport (`TokioChildProcess`)
//! - `streamable_http` transport (`StreamableHttpClientTransport`)
//!
//! Each configured MCP server is mounted as an isolated rutis child plugin so
//! failures are isolated and `fiber.dispose()` cleanly tears down both the
//! registered tools and the underlying MCP transport/child process.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use futures::future::BoxFuture;
use http::{HeaderName, HeaderValue};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ResourceContents};
use rmcp::service::{Peer, RoleClient, RunningService, ServiceExt};
use rmcp::transport::TokioChildProcess;
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
};
use rutis::{Ctx, Plugin};
use rutis_pi_core::{
    NoticeLevel, PluginNotice, ToolHandler, ToolOutput, ToolRegistry, ToolSource, ToolSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::Command;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum McpTransportConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
    },
    StreamableHttp {
        url: String,
        #[serde(default)]
        auth_token: Option<String>,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(flatten)]
    pub transport: McpTransportConfig,
    /// Prefix for registered tool names. Defaults to `mcp__{name}__`.
    #[serde(default)]
    pub tool_prefix: Option<String>,
}

fn default_true() -> bool {
    true
}

impl McpServerConfig {
    pub fn effective_prefix(&self) -> String {
        self.tool_prefix
            .clone()
            .unwrap_or_else(|| format!("mcp__{}__", sanitize_ident(&self.name)))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: Vec<McpServerConfig>,
    #[serde(default = "default_connect_timeout_secs")]
    pub connect_timeout_secs: u64,
    #[serde(default = "default_call_timeout_secs")]
    pub call_timeout_secs: u64,
}

fn default_connect_timeout_secs() -> u64 {
    15
}

fn default_call_timeout_secs() -> u64 {
    60
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            servers: Vec::new(),
            connect_timeout_secs: default_connect_timeout_secs(),
            call_timeout_secs: default_call_timeout_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum McpServerState {
    Disabled,
    Connected { tools: Vec<String> },
    Failed { error: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerStatus {
    pub name: String,
    pub state: McpServerState,
}

/// Service exposed by `McpPlugin` so TUI / CLI can inspect MCP server states.
#[derive(Default)]
pub struct McpService {
    statuses: RwLock<HashMap<String, McpServerStatus>>,
}

impl McpService {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_status(&self, name: impl Into<String>, state: McpServerState) {
        let name = name.into();
        self.statuses
            .write()
            .unwrap()
            .insert(name.clone(), McpServerStatus { name, state });
    }

    pub fn remove_status(&self, name: &str) {
        self.statuses.write().unwrap().remove(name);
    }

    pub fn list(&self) -> Vec<McpServerStatus> {
        let mut items: Vec<_> = self.statuses.read().unwrap().values().cloned().collect();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        items
    }
}

pub struct McpPlugin {
    config: McpConfig,
}

impl McpPlugin {
    pub fn new(config: McpConfig) -> Self {
        Self { config }
    }
}

impl Plugin for McpPlugin {
    type Deps = Arc<ToolRegistry>;

    async fn apply(&self, ctx: &Ctx, _reg: Arc<ToolRegistry>) -> rutis::Result {
        ctx.provide(McpService::new())?;
        let svc = ctx.get::<McpService>().expect("McpService just provided");

        let connect_timeout = Duration::from_secs(self.config.connect_timeout_secs);
        let call_timeout = Duration::from_secs(self.config.call_timeout_secs);

        for server in &self.config.servers {
            if !server.enabled {
                svc.set_status(&server.name, McpServerState::Disabled);
                continue;
            }
            ctx.plugin(McpServerPlugin {
                server: server.clone(),
                connect_timeout,
                call_timeout,
            });
        }

        Ok(())
    }
}

struct McpServerPlugin {
    server: McpServerConfig,
    connect_timeout: Duration,
    call_timeout: Duration,
}

impl Plugin for McpServerPlugin {
    type Deps = (Arc<ToolRegistry>, Arc<McpService>);

    async fn apply(
        &self,
        ctx: &Ctx,
        (reg, svc): (Arc<ToolRegistry>, Arc<McpService>),
    ) -> rutis::Result {
        let server_name = self.server.name.clone();
        let prefix = self.server.effective_prefix();

        let connect_res = tokio::time::timeout(
            self.connect_timeout,
            connect_client(&self.server.transport),
        )
        .await;

        let running = match connect_res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                let msg = format!("MCP server '{}' failed to connect: {e}", server_name);
                warn!("{msg}");
                svc.set_status(&server_name, McpServerState::Failed { error: e });
                let _ = ctx.emit(PluginNotice {
                    plugin: "mcp".into(),
                    level: NoticeLevel::Warn,
                    message: msg,
                });
                return Ok(());
            }
            Err(_) => {
                let err = format!(
                    "connection timed out after {}s",
                    self.connect_timeout.as_secs()
                );
                let msg = format!("MCP server '{}' {err}", server_name);
                warn!("{msg}");
                svc.set_status(&server_name, McpServerState::Failed { error: err });
                let _ = ctx.emit(PluginNotice {
                    plugin: "mcp".into(),
                    level: NoticeLevel::Warn,
                    message: msg,
                });
                return Ok(());
            }
        };

        if let Err(e) = attach_running_client(
            ctx,
            &reg,
            &svc,
            server_name.clone(),
            prefix,
            self.call_timeout,
            running,
        )
        .await
        {
            let msg = format!("MCP server '{}' failed to list tools: {e}", server_name);
            warn!("{msg}");
            svc.set_status(&server_name, McpServerState::Failed { error: e });
            let _ = ctx.emit(PluginNotice {
                plugin: "mcp".into(),
                level: NoticeLevel::Warn,
                message: msg,
            });
        }

        Ok(())
    }
}

async fn connect_client(
    transport: &McpTransportConfig,
) -> Result<RunningService<RoleClient, ()>, String> {
    match transport {
        McpTransportConfig::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            let mut cmd = Command::new(command);
            cmd.args(args);
            for (k, v) in env {
                cmd.env(k, v);
            }
            if let Some(dir) = cwd {
                cmd.current_dir(dir);
            }
            let child = TokioChildProcess::new(cmd)
                .map_err(|e| format!("failed to spawn stdio MCP server '{command}': {e}"))?;
            ().serve(child)
                .await
                .map_err(|e| format!("MCP stdio handshake failed: {e}"))
        }
        McpTransportConfig::StreamableHttp {
            url,
            auth_token,
            headers,
        } => {
            let mut cfg = StreamableHttpClientTransportConfig::with_uri(url.as_str());
            if let Some(tok) = auth_token {
                cfg = cfg.auth_header(tok.clone());
            }
            if !headers.is_empty() {
                let mut custom = HashMap::new();
                for (k, v) in headers {
                    let name = HeaderName::from_bytes(k.as_bytes())
                        .map_err(|e| format!("invalid header name '{k}': {e}"))?;
                    let val = HeaderValue::from_str(v)
                        .map_err(|e| format!("invalid header value for '{k}': {e}"))?;
                    custom.insert(name, val);
                }
                cfg = cfg.custom_headers(custom);
            }
            let transport = StreamableHttpClientTransport::from_config(cfg);
            ().serve(transport)
                .await
                .map_err(|e| format!("MCP streamable HTTP handshake failed: {e}"))
        }
    }
}

/// Shared helper to discover tools on an already-connected `RunningService<RoleClient, ()>`,
/// register them scoped to `ctx`, and attach an `effect` to cancel the client on dispose.
pub async fn attach_running_client(
    ctx: &Ctx,
    reg: &Arc<ToolRegistry>,
    svc: &Arc<McpService>,
    server_name: String,
    prefix: String,
    call_timeout: Duration,
    running: RunningService<RoleClient, ()>,
) -> Result<Vec<String>, String> {
    let peer = running.peer().clone();
    let tools = peer
        .list_all_tools()
        .await
        .map_err(|e| format!("list_all_tools error: {e}"))?;

    let mut registered_names = Vec::with_capacity(tools.len());
    for tool in tools {
        let remote_name = tool.name.to_string();
        let local_name = format!("{prefix}{}", sanitize_ident(&remote_name));
        let description = tool
            .description
            .as_deref()
            .unwrap_or("MCP tool")
            .to_owned();
        let input_schema = Value::Object((*tool.input_schema).clone());

        let adapter = McpToolAdapter {
            server_name: server_name.clone(),
            local_name: local_name.clone(),
            remote_name,
            description,
            input_schema,
            peer: peer.clone(),
            call_timeout,
        };
        reg.register_scoped(ctx, Arc::new(adapter))
            .map_err(|e| format!("register tool '{local_name}' failed: {e}"))?;
        registered_names.push(local_name);
    }

    info!(
        server = %server_name,
        tool_count = registered_names.len(),
        "MCP server connected"
    );
    svc.set_status(
        server_name.clone(),
        McpServerState::Connected {
            tools: registered_names.clone(),
        },
    );

    let running_holder = Arc::new(Mutex::new(Some(running)));
    let svc_cleanup = Arc::clone(svc);
    let name_cleanup = server_name.clone();
    ctx.effect(move || async move {
        svc_cleanup.remove_status(&name_cleanup);
        if let Some(svc_handle) = running_holder.lock().await.take() {
            let _ = svc_handle.cancel().await;
        }
        Ok(())
    })
    .map_err(|e| format!("register cleanup effect failed: {e}"))?;

    Ok(registered_names)
}

struct McpToolAdapter {
    server_name: String,
    local_name: String,
    remote_name: String,
    description: String,
    input_schema: Value,
    peer: Peer<RoleClient>,
    call_timeout: Duration,
}

impl ToolHandler for McpToolAdapter {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.local_name.clone(),
            description: format!("[MCP:{}] {}", self.server_name, self.description),
            input_schema: self.input_schema.clone(),
        }
    }

    fn source(&self) -> ToolSource {
        ToolSource::Mcp {
            server: self.server_name.clone(),
        }
    }

    fn execute<'a>(
        &'a self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let mut params = CallToolRequestParams::new(self.remote_name.clone());
            if let Value::Object(map) = input {
                params = params.with_arguments(map);
            }

            let call_fut = self.peer.call_tool(params);
            let res = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return ToolOutput::err(format!("MCP tool '{}' cancelled", self.local_name));
                }
                timed = tokio::time::timeout(self.call_timeout, call_fut) => {
                    match timed {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => {
                            return ToolOutput::err(format!(
                                "MCP tool '{}' call failed: {e}",
                                self.local_name
                            ));
                        }
                        Err(_) => {
                            return ToolOutput::err(format!(
                                "MCP tool '{}' timed out after {}s",
                                self.local_name,
                                self.call_timeout.as_secs()
                            ));
                        }
                    }
                }
            };

            format_call_tool_result(res)
        })
    }
}

fn format_call_tool_result(res: CallToolResult) -> ToolOutput {
    let is_error = res.is_error.unwrap_or(false);
    let mut chunks = Vec::new();

    for block in res.content {
        match block {
            ContentBlock::Text(t) => chunks.push(t.text),
            ContentBlock::Image(img) => {
                chunks.push(format!(
                    "[image: {} ({} base64 bytes)]",
                    img.mime_type,
                    img.data.len()
                ));
            }
            ContentBlock::Audio(aud) => {
                chunks.push(format!(
                    "[audio: {} ({} base64 bytes)]",
                    aud.mime_type,
                    aud.data.len()
                ));
            }
            ContentBlock::Resource(emb) => match emb.resource {
                ResourceContents::TextResourceContents { uri, text, .. } => {
                    chunks.push(format!("[resource {uri}]\n{text}"));
                }
                ResourceContents::BlobResourceContents {
                    uri,
                    mime_type,
                    blob,
                    ..
                } => {
                    chunks.push(format!(
                        "[binary resource {uri} ({}, {} base64 bytes)]",
                        mime_type.as_deref().unwrap_or("application/octet-stream"),
                        blob.len()
                    ));
                }
                other => {
                    chunks.push(
                        serde_json::to_string(&other)
                            .unwrap_or_else(|_| "[resource]".into()),
                    );
                }
            },
            ContentBlock::ResourceLink(link) => {
                chunks.push(format!("[resource_link: {} ({})]", link.name, link.uri));
            }
            other => {
                chunks.push(
                    serde_json::to_string(&other).unwrap_or_else(|_| "[content]".into()),
                );
            }
        }
    }

    if let Some(structured) = res.structured_content {
        if let Ok(s) = serde_json::to_string_pretty(&structured) {
            chunks.push(s);
        }
    }

    let body = if chunks.is_empty() {
        "(empty MCP tool result)".into()
    } else {
        chunks.join("\n")
    };

    if is_error {
        ToolOutput::err(body)
    } else {
        ToolOutput::ok(body)
    }
}

fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rmcp::handler::server::ServerHandler;
    use rmcp::model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
        PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    };
    use rmcp::service::{RequestContext, RoleServer};
    use rutis::host::CtxHost;
    use rutis_pi_core::ToolRegistryPlugin;
    use serde_json::json;

    use super::*;

    #[derive(Clone)]
    struct MockMcpServer;

    impl ServerHandler for MockMcpServer {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<RoleServer>,
        ) -> Result<ListToolsResult, rmcp::ErrorData> {
            let schema = json!({
                "type": "object",
                "properties": {
                    "a": { "type": "integer" },
                    "b": { "type": "integer" }
                },
                "required": ["a", "b"]
            })
            .as_object()
            .cloned()
            .unwrap();
            let tool = Tool::new("add", "Add two integers", Arc::new(schema));
            Ok(ListToolsResult::with_all_items(vec![tool]))
        }

        async fn call_tool(
            &self,
            request: CallToolRequestParams,
            _context: RequestContext<RoleServer>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            let args = request.arguments.unwrap_or_default();
            let a = args.get("a").and_then(Value::as_i64).unwrap_or(0);
            let b = args.get("b").and_then(Value::as_i64).unwrap_or(0);
            Ok(CallToolResult::success(vec![ContentBlock::text(format!(
                "{}",
                a + b
            ))])
            .into())
        }
    }

    struct DuplexMcpPlugin {
        client_io: Mutex<Option<tokio::io::DuplexStream>>,
    }

    impl Plugin for DuplexMcpPlugin {
        type Deps = (Arc<ToolRegistry>, Arc<McpService>);

        async fn apply(
            &self,
            ctx: &Ctx,
            (reg, svc): (Arc<ToolRegistry>, Arc<McpService>),
        ) -> rutis::Result {
            let io = self.client_io.lock().await.take().unwrap();
            let running = ().serve(io).await.map_err(|e| rutis::Error::msg(e.to_string()))?;
            attach_running_client(
                ctx,
                &reg,
                &svc,
                "calc".into(),
                "mcp__calc__".into(),
                Duration::from_secs(5),
                running,
            )
            .await
            .map_err(rutis::Error::msg)?;
            Ok(())
        }
    }

    #[tokio::test]
    async fn mcp_plugin_discovers_calls_and_disposes_tools() {
        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = tokio::spawn(async move {
            let running = MockMcpServer.serve(server_io).await.unwrap();
            let _ = running.waiting().await;
        });

        let root = Ctx::root().unwrap();
        let t = Duration::from_secs(5);
        root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
        root.plugin(McpPlugin::new(McpConfig::default()))
            .running(t)
            .await
            .unwrap();

        let mcp_fiber = root.plugin(DuplexMcpPlugin {
            client_io: Mutex::new(Some(client_io)),
        });
        mcp_fiber.running(t).await.unwrap();

        let reg = root.get::<ToolRegistry>().unwrap();
        let tool = reg.get("mcp__calc__add").expect("MCP tool registered");
        assert_eq!(
            tool.source(),
            ToolSource::Mcp {
                server: "calc".into()
            }
        );

        let out = tool
            .execute(json!({"a": 19, "b": 23}), CancellationToken::new())
            .await;
        assert!(out.ok && out.content == "42", "{out:?}");

        let svc = root.get::<McpService>().unwrap();
        assert_eq!(svc.list().len(), 1);

        // Dispose MCP server fiber -> tool unregistered, status cleared, server exits.
        mcp_fiber.dispose().await.unwrap();
        assert!(reg.get("mcp__calc__add").is_none());
        assert!(svc.list().is_empty());

        root.shutdown().await.unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(2), server_task).await;
    }
}
