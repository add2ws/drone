//! drone-llm: lightweight dual-protocol (OpenAI-compatible & Anthropic Messages) SSE LLM plugin.

mod anthropic;
mod openai;
mod sse;

use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use rutis::{Ctx, Plugin};
use drone_core::{LlmError, LlmProvider, LlmRequest, StreamEvent};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Protocol {
    #[default]
    #[serde(rename = "openai", alias = "open-ai", alias = "openai-compatible")]
    OpenAi,
    #[serde(rename = "anthropic")]
    Anthropic,
}

impl std::fmt::Display for Protocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Protocol::OpenAi => write!(f, "openai"),
            Protocol::Anthropic => write!(f, "anthropic"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    pub protocol: Protocol,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub max_retries: u32,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            protocol: Protocol::OpenAi,
            base_url: "https://api.openai.com/v1".into(),
            api_key: String::new(),
            model: "gpt-4o-mini".into(),
            max_tokens: None,
            temperature: None,
            max_retries: 2,
        }
    }
}

pub struct HttpLlmProvider {
    config: LlmConfig,
    client: reqwest::Client,
}

impl HttpLlmProvider {
    pub fn new(config: LlmConfig) -> Result<Self, LlmError> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| LlmError::Http(format_error_chain(&e)))?;
        Ok(Self { config, client })
    }

    fn endpoint(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        match self.config.protocol {
            Protocol::OpenAi => {
                if base.ends_with("/chat/completions") {
                    base.to_owned()
                } else if base.ends_with("/v1") {
                    format!("{base}/chat/completions")
                } else {
                    format!("{base}/v1/chat/completions")
                }
            }
            Protocol::Anthropic => {
                if base.ends_with("/v1/messages") {
                    base.to_owned()
                } else if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
        }
    }

    async fn send_with_retry(
        &self,
        req: &LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, LlmError> {
        let url = self.endpoint();
        let body = match self.config.protocol {
            Protocol::OpenAi => openai::build_openai_body(&self.config, req),
            Protocol::Anthropic => anthropic::build_anthropic_body(&self.config, req),
        };

        let mut attempt: u32 = 0;
        loop {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }

            let mut builder = self.client.post(&url).json(&body);
            match self.config.protocol {
                Protocol::OpenAi => {
                    if !self.config.api_key.is_empty() {
                        builder = builder.bearer_auth(&self.config.api_key);
                    }
                }
                Protocol::Anthropic => {
                    if !self.config.api_key.is_empty() {
                        builder = builder.header("x-api-key", &self.config.api_key);
                    }
                    builder = builder.header("anthropic-version", "2023-06-01");
                }
            }

            let send_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                r = builder.send() => r,
            };

            match send_res {
                Ok(resp) if resp.status().is_success() => {
                    let is_json = resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
                    if is_json {
                        let status_code = resp.status();
                        let status = status_code.as_u16();
                        let headers = resp.headers().clone();
                        let body_res = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                            r = resp.text() => r,
                        };
                        let detail = format_api_error_body(&url, status_code, &headers, body_res);
                        return Err(LlmError::Api {
                            status,
                            body: format!("unexpected JSON response (expected SSE stream): {detail}"),
                        });
                    }
                    return Ok(resp);
                }
                Ok(resp) => {
                    let status_code = resp.status();
                    let status = status_code.as_u16();
                    let headers = resp.headers().clone();
                    let body_res = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                        r = resp.text() => r,
                    };
                    let retryable = status == 429 || (500..600).contains(&status);
                    if retryable && attempt < self.config.max_retries {
                        attempt += 1;
                        let delay = Duration::from_millis(300 * (1u64 << (attempt - 1)));
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                            _ = tokio::time::sleep(delay) => {}
                        }
                        continue;
                    }
                    let detail = format_api_error_body(&url, status_code, &headers, body_res);
                    return Err(LlmError::Api {
                        status,
                        body: detail,
                    });
                }
                Err(err) => {
                    if attempt < self.config.max_retries {
                        attempt += 1;
                        let delay = Duration::from_millis(300 * (1u64 << (attempt - 1)));
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                            _ = tokio::time::sleep(delay) => {}
                        }
                        continue;
                    }
                    return Err(LlmError::Http(format!(
                        "{} (url={url})",
                        format_error_chain(&err)
                    )));
                }
            }
        }
    }
}

pub(crate) fn format_error_chain(err: &dyn std::error::Error) -> String {
    let mut parts = vec![err.to_string()];
    let mut cur = err.source();
    while let Some(src) = cur {
        let s = src.to_string();
        if !parts.iter().any(|p| p == &s) {
            parts.push(s);
        }
        cur = src.source();
    }
    parts.join(": ")
}

pub(crate) fn extract_json_error_summary(val: &serde_json::Value) -> Option<String> {
    if let Some(err_val) = val.get("error") {
        if let Some(s) = err_val.as_str() {
            if !s.trim().is_empty() {
                return Some(s.trim().to_owned());
            }
        } else if let Some(obj) = err_val.as_object() {
            let mut tags = Vec::new();
            if let Some(t) = obj.get("type").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                tags.push(t.to_owned());
            }
            if let Some(c) = obj.get("code") {
                if let Some(s) = c.as_str().filter(|s| !s.is_empty()) {
                    if !tags.iter().any(|t| t == s) {
                        tags.push(s.to_owned());
                    }
                } else if c.is_number() {
                    tags.push(c.to_string());
                }
            }
            let msg = obj
                .get("message")
                .or_else(|| obj.get("msg"))
                .or_else(|| obj.get("detail"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let param = obj
                .get("param")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());

            if msg.is_some() || !tags.is_empty() {
                let mut out = String::new();
                if !tags.is_empty() {
                    out.push('[');
                    out.push_str(&tags.join("/"));
                    out.push(']');
                    if msg.is_some() {
                        out.push(' ');
                    }
                }
                if let Some(m) = msg {
                    out.push_str(m);
                }
                if let Some(p) = param {
                    out.push_str(&format!(" (param={p})"));
                }
                return Some(out);
            }
        }
    }

    for key in ["message", "detail", "error_description", "msg"] {
        if let Some(s) = val.get(key).and_then(|v| v.as_str()).map(str::trim) {
            if !s.is_empty() {
                return Some(s.to_owned());
            }
        }
    }
    None
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}… (truncated)")
    } else {
        taken
    }
}

fn format_api_error_body(
    url: &str,
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    body_res: Result<String, reqwest::Error>,
) -> String {
    let req_id = [
        "x-request-id",
        "request-id",
        "anthropic-request-id",
        "cf-ray",
    ]
    .iter()
    .find_map(|name| {
        headers
            .get(*name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|v| format!("{name}={v}"))
    });

    let mut meta = vec![format!("url={url}")];
    if let Some(id) = req_id {
        meta.push(id);
    }
    let meta_str = meta.join(", ");

    let raw = match body_res {
        Ok(text) => text.replace("\r\n", "\n"),
        Err(e) => {
            return format!(
                "{} (failed to read response body: {}; {meta_str})",
                status.canonical_reason().unwrap_or("HTTP error"),
                format_error_chain(&e)
            );
        }
    };

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return format!(
            "{} (empty response body; {meta_str})",
            status.canonical_reason().unwrap_or("HTTP error")
        );
    }

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(summary) = extract_json_error_summary(&val) {
            let compact = serde_json::to_string(&val).unwrap_or_else(|_| trimmed.to_owned());
            let compact_trunc = truncate_chars(&compact, 1200);
            return format!("{summary}\nmeta: {meta_str}\nraw: {compact_trunc}");
        }
    }

    format!(
        "{}\nmeta: {meta_str}",
        truncate_chars(trimmed, 1500)
    )
}

impl LlmProvider for HttpLlmProvider {
    fn provider_name(&self) -> &str {
        match self.config.protocol {
            Protocol::OpenAi => "openai",
            Protocol::Anthropic => "anthropic",
        }
    }

    fn model_id(&self) -> &str {
        &self.config.model
    }

    fn stream<'a>(
        &'a self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let resp = self.send_with_retry(&req, &cancel).await?;
            let stream = match self.config.protocol {
                Protocol::OpenAi => openai::decode_openai_sse(resp, cancel),
                Protocol::Anthropic => anthropic::decode_anthropic_sse(resp, cancel),
            };
            Ok(stream)
        })
    }
}

pub struct LlmPlugin {
    config: LlmConfig,
}

impl LlmPlugin {
    pub fn new(config: LlmConfig) -> Self {
        Self { config }
    }
}

impl Plugin for LlmPlugin {
    type Deps = ();

    async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
        let provider = HttpLlmProvider::new(self.config.clone()).map_err(|e| {
            rutis::Error::from(rutis::host::ErrorKind::Validation {
                issues: vec![e.to_string()],
            })
        })?;
        let svc: Arc<dyn LlmProvider> = Arc::new(provider);
        ctx.provide_as::<dyn LlmProvider>(svc)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use drone_core::{Message, StopReason, SystemBlock};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    async fn spawn_mock_sse_server(responses: Vec<(u16, String)>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for (status, body) in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let reason = if status == 200 { "OK" } else { "ERR" };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn openai_sse_parses_reasoning_text_tool_calls_and_retries_503() {
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":7}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned();

        let base = spawn_mock_sse_server(vec![(503, "busy".into()), (200, sse_body)]).await;
        let llm = HttpLlmProvider::new(LlmConfig {
            protocol: Protocol::OpenAi,
            base_url: base,
            api_key: "sk-test".into(),
            model: "test".into(),
            max_retries: 2,
            ..Default::default()
        })
        .unwrap();

        let req = LlmRequest {
            system_blocks: vec![SystemBlock::new("core", "sys")],
            messages: vec![Message::user("hi")],
            tools: vec![],
        };
        let events: Vec<_> = llm
            .stream(req, CancellationToken::new())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert!(events.iter().any(|e| matches!(e, StreamEvent::ReasoningDelta(s) if s == "think")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta(s) if s == "Hello ")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::ToolCallDelta { id: Some(id), name: Some(n), .. } if id == "call_1" && n == "read")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::Usage(u) if u.input_tokens == 15 && u.output_tokens == 7)));
    }

    #[tokio::test]
    async fn anthropic_sse_parses_thinking_text_and_tool_use() {
        let sse_body = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":21}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"bash\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"command\\\":\\\"ls\\\"}\"}}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
        )
        .to_owned();

        let base = spawn_mock_sse_server(vec![(200, sse_body)]).await;
        let llm = HttpLlmProvider::new(LlmConfig {
            protocol: Protocol::Anthropic,
            base_url: base,
            api_key: "sk-ant".into(),
            model: "claude-test".into(),
            max_retries: 0,
            ..Default::default()
        })
        .unwrap();

        let req = LlmRequest {
            system_blocks: vec![SystemBlock::new("core", "sys")],
            messages: vec![Message::user("hi")],
            tools: vec![],
        };
        let events: Vec<_> = llm
            .stream(req, CancellationToken::new())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert!(events.iter().any(|e| matches!(e, StreamEvent::ReasoningDelta(s) if s == "hmm")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta(s) if s == "ok")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::ToolCallDelta { id: Some(id), name: Some(n), .. } if id == "tu_1" && n == "bash")));
        assert!(events.iter().any(|e| matches!(e, StreamEvent::Done { stop_reason: StopReason::ToolUse })));
    }

    #[tokio::test]
    async fn api_error_extracts_json_details_and_empty_body() {
        let err_json = r#"{
            "error": {
                "type": "invalid_request_error",
                "code": "model_not_found",
                "message": "The model `foo-bar` does not exist",
                "param": "model"
            }
        }"#
        .to_owned();

        let base = spawn_mock_sse_server(vec![(404, err_json), (502, String::new())]).await;
        let llm = HttpLlmProvider::new(LlmConfig {
            protocol: Protocol::OpenAi,
            base_url: base,
            api_key: "sk-test".into(),
            model: "foo-bar".into(),
            max_retries: 0,
            ..Default::default()
        })
        .unwrap();

        let req = LlmRequest {
            system_blocks: vec![],
            messages: vec![Message::user("hi")],
            tools: vec![],
        };
        let err = match llm.stream(req.clone(), CancellationToken::new()).await {
            Ok(_) => panic!("expected 404 error"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(msg.contains("404"), "msg={msg}");
        assert!(msg.contains("model_not_found"), "msg={msg}");
        assert!(msg.contains("The model `foo-bar` does not exist"), "msg={msg}");
        assert!(msg.contains("param=model"), "msg={msg}");
        assert!(msg.contains("url=http://"), "msg={msg}");

        let err2 = match llm.stream(req, CancellationToken::new()).await {
            Ok(_) => panic!("expected 502 error"),
            Err(e) => e,
        };
        let msg2 = err2.to_string();
        assert!(msg2.contains("502"), "msg2={msg2}");
        assert!(msg2.contains("empty response body"), "msg2={msg2}");
    }

    #[tokio::test]
    async fn openai_stream_surfaces_midstream_json_error() {
        let sse_err = "data: {\"error\":{\"type\":\"server_error\",\"message\":\"upstream overloaded\"}}\n\n".to_owned();
        let base = spawn_mock_sse_server(vec![(200, sse_err)]).await;
        let llm = HttpLlmProvider::new(LlmConfig {
            protocol: Protocol::OpenAi,
            base_url: base,
            api_key: "sk-test".into(),
            model: "test".into(),
            max_retries: 0,
            ..Default::default()
        })
        .unwrap();

        let req = LlmRequest {
            system_blocks: vec![],
            messages: vec![Message::user("hi")],
            tools: vec![],
        };
        let mut stream = llm.stream(req, CancellationToken::new()).await.unwrap();
        let first = stream.next().await.expect("one item");
        let err = first.expect_err("expected mid-stream error");
        assert!(err.to_string().contains("upstream overloaded"), "err={err}");
    }
}
