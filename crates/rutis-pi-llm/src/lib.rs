//! rutis-pi-llm: lightweight dual-protocol (OpenAI-compatible & Anthropic Messages) SSE LLM plugin.

mod anthropic;
mod openai;
mod sse;

use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use rutis::{Ctx, Plugin};
use rutis_pi_core::{LlmError, LlmProvider, LlmRequest, StreamEvent};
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
            .build()
            .map_err(|e| LlmError::Http(e.to_string()))?;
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
                Ok(resp) if resp.status().is_success() => return Ok(resp),
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let text = resp.text().await.unwrap_or_default();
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
                    return Err(LlmError::Api { status, body: text });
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
                    return Err(LlmError::Http(err.to_string()));
                }
            }
        }
    }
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
    use rutis_pi_core::{Message, StopReason, SystemBlock};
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
}
