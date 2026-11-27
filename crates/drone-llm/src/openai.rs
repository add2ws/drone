use futures::stream::{BoxStream, StreamExt};
use drone_core::{
    ContentPart, LlmError, LlmRequest, Message, Role, StopReason, StreamEvent, Usage,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::LlmConfig;
use crate::sse::parse_sse_stream;

pub fn build_openai_body(cfg: &LlmConfig, req: &LlmRequest) -> Value {
    let mut messages = Vec::new();
    let system = req.combined_system_prompt();
    if !system.is_empty() {
        messages.push(json!({
            "role": "system",
            "content": system,
        }));
    }

    for msg in &req.messages {
        append_openai_message(&mut messages, msg);
    }

    let mut body = json!({
        "model": cfg.model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    if let Some(max_tokens) = cfg.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(temp) = cfg.temperature {
        body["temperature"] = json!(temp);
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();
        body["tools"] = Value::Array(tools);
    }
    body
}

fn append_openai_message(out: &mut Vec<Value>, msg: &Message) {
    match msg.role {
        Role::System => {
            let text = msg.text_content();
            if !text.is_empty() {
                out.push(json!({ "role": "system", "content": text }));
            }
        }
        Role::User => {
            let text = msg.text_content();
            out.push(json!({ "role": "user", "content": text }));
        }
        Role::Assistant => {
            let mut text = String::new();
            let mut tool_calls = Vec::new();
            for part in &msg.parts {
                match part {
                    ContentPart::Text { text: t } => text.push_str(t),
                    ContentPart::ToolUse { id, name, input } => {
                        let args = match input {
                            Value::String(s) => s.clone(),
                            other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                        };
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args,
                            }
                        }));
                    }
                    ContentPart::Reasoning { .. } | ContentPart::ToolResult { .. } => {}
                }
            }
            let mut obj = json!({ "role": "assistant" });
            if !text.is_empty() || tool_calls.is_empty() {
                obj["content"] = Value::String(text);
            } else {
                obj["content"] = Value::Null;
            }
            if !tool_calls.is_empty() {
                obj["tool_calls"] = Value::Array(tool_calls);
            }
            out.push(obj);
        }
        Role::Tool => {
            for part in &msg.parts {
                if let ContentPart::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } = part
                {
                    out.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": content,
                    }));
                }
            }
        }
    }
}

pub fn decode_openai_sse(
    resp: reqwest::Response,
    cancel: CancellationToken,
) -> BoxStream<'static, Result<StreamEvent, LlmError>> {
    let sse = parse_sse_stream(resp, cancel);
    let stream = sse.flat_map(|item| {
        let mut events: Vec<Result<StreamEvent, LlmError>> = Vec::new();
        match item {
            Err(e) => events.push(Err(e)),
            Ok(ev) => {
                let data = ev.data.trim();
                if data.is_empty() {
                    // ignore
                } else if data == "[DONE]" {
                    events.push(Ok(StreamEvent::Done {
                        stop_reason: StopReason::EndTurn,
                    }));
                } else {
                    match serde_json::from_str::<Value>(data) {
                        Err(e) => {
                            events.push(Err(LlmError::Parse(format!(
                                "invalid openai sse json: {e}: {data}"
                            ))));
                        }
                        Ok(val) => {
                            if val.get("error").is_some() {
                                let detail = crate::extract_json_error_summary(&val)
                                    .map(|s| format!("{s}\nraw: {data}"))
                                    .unwrap_or_else(|| data.to_owned());
                                events.push(Err(LlmError::Api {
                                    status: 200,
                                    body: detail,
                                }));
                                return futures::stream::iter(events);
                            }

                            if let Some(usage) = val.get("usage").and_then(Value::as_object) {
                                let input_tokens = usage
                                    .get("prompt_tokens")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                let output_tokens = usage
                                    .get("completion_tokens")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                if input_tokens > 0 || output_tokens > 0 {
                                    events.push(Ok(StreamEvent::Usage(Usage {
                                        input_tokens,
                                        output_tokens,
                                    })));
                                }
                            }

                            if let Some(choice) = val
                                .get("choices")
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                            {
                                if let Some(delta) = choice.get("delta") {
                                    if let Some(r) = delta
                                        .get("reasoning_content")
                                        .or_else(|| delta.get("reasoning"))
                                        .and_then(Value::as_str)
                                    {
                                        if !r.is_empty() {
                                            events.push(Ok(StreamEvent::ReasoningDelta(
                                                r.to_owned(),
                                            )));
                                        }
                                    }
                                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                                        if !c.is_empty() {
                                            events.push(Ok(StreamEvent::TextDelta(c.to_owned())));
                                        }
                                    }
                                    if let Some(tcs) =
                                        delta.get("tool_calls").and_then(Value::as_array)
                                    {
                                        for tc in tcs {
                                            let index = tc
                                                .get("index")
                                                .and_then(Value::as_u64)
                                                .unwrap_or(0)
                                                as usize;
                                            let id = tc
                                                .get("id")
                                                .and_then(Value::as_str)
                                                .map(ToOwned::to_owned);
                                            let func = tc.get("function");
                                            let name = func
                                                .and_then(|f| f.get("name"))
                                                .and_then(Value::as_str)
                                                .map(ToOwned::to_owned);
                                            let args_delta = func
                                                .and_then(|f| f.get("arguments"))
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_owned();
                                            events.push(Ok(StreamEvent::ToolCallDelta {
                                                index,
                                                id,
                                                name,
                                                args_delta,
                                            }));
                                        }
                                    }
                                }

                                if let Some(reason) =
                                    choice.get("finish_reason").and_then(Value::as_str)
                                {
                                    let stop_reason = match reason {
                                        "stop" => StopReason::EndTurn,
                                        "tool_calls" => StopReason::ToolUse,
                                        "length" => StopReason::MaxTokens,
                                        other => StopReason::Other(other.to_owned()),
                                    };
                                    events.push(Ok(StreamEvent::Done { stop_reason }));
                                }
                            }
                        }
                    }
                }
            }
        }
        futures::stream::iter(events)
    });

    Box::pin(stream)
}
