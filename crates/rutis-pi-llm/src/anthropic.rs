use futures::stream::{BoxStream, StreamExt};
use rutis_pi_core::{
    ContentPart, LlmError, LlmRequest, Message, Role, StopReason, StreamEvent, Usage,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::LlmConfig;
use crate::sse::parse_sse_stream;

pub fn build_anthropic_body(cfg: &LlmConfig, req: &LlmRequest) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    let mut pending_tool_results: Vec<Value> = Vec::new();

    let flush_tool_results = |pending: &mut Vec<Value>, msgs: &mut Vec<Value>| {
        if !pending.is_empty() {
            let blocks = std::mem::take(pending);
            msgs.push(json!({
                "role": "user",
                "content": blocks,
            }));
        }
    };

    for msg in &req.messages {
        if msg.role == Role::Tool {
            for part in &msg.parts {
                if let ContentPart::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    ..
                } = part
                {
                    pending_tool_results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                        "is_error": is_error,
                    }));
                }
            }
            continue;
        }
        flush_tool_results(&mut pending_tool_results, &mut messages);
        append_anthropic_message(&mut messages, msg);
    }
    flush_tool_results(&mut pending_tool_results, &mut messages);

    let max_tokens = cfg.max_tokens.unwrap_or(4096);
    let mut body = json!({
        "model": cfg.model,
        "max_tokens": max_tokens,
        "messages": messages,
        "stream": true,
    });

    let system = req.combined_system_prompt();
    if !system.is_empty() {
        body["system"] = Value::String(system);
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
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                })
            })
            .collect();
        body["tools"] = Value::Array(tools);
    }
    body
}

fn append_anthropic_message(out: &mut Vec<Value>, msg: &Message) {
    match msg.role {
        Role::User => {
            out.push(json!({
                "role": "user",
                "content": msg.text_content(),
            }));
        }
        Role::Assistant => {
            let mut blocks = Vec::new();
            for part in &msg.parts {
                match part {
                    ContentPart::Text { text } if !text.is_empty() => {
                        blocks.push(json!({ "type": "text", "text": text }));
                    }
                    ContentPart::ToolUse { id, name, input } => {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": input,
                        }));
                    }
                    _ => {}
                }
            }
            if !blocks.is_empty() {
                out.push(json!({
                    "role": "assistant",
                    "content": blocks,
                }));
            }
        }
        Role::System | Role::Tool => {}
    }
}

pub fn decode_anthropic_sse(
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
                    return futures::stream::iter(events);
                }
                let val: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(e) => {
                        events.push(Err(LlmError::Parse(format!(
                            "invalid anthropic sse json: {e}: {data}"
                        ))));
                        return futures::stream::iter(events);
                    }
                };
                let ev_type = ev
                    .event
                    .as_deref()
                    .or_else(|| val.get("type").and_then(Value::as_str))
                    .unwrap_or("");

                match ev_type {
                    "message_start" => {
                        if let Some(inp) = val
                            .get("message")
                            .and_then(|m| m.get("usage"))
                            .and_then(|u| u.get("input_tokens"))
                            .and_then(Value::as_u64)
                        {
                            events.push(Ok(StreamEvent::Usage(Usage {
                                input_tokens: inp,
                                output_tokens: 0,
                            })));
                        }
                    }
                    "content_block_start" => {
                        let index = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if let Some(cb) = val.get("content_block") {
                            if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                                let id = cb
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .map(ToOwned::to_owned);
                                let name = cb
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .map(ToOwned::to_owned);
                                events.push(Ok(StreamEvent::ToolCallDelta {
                                    index,
                                    id,
                                    name,
                                    args_delta: String::new(),
                                }));
                            }
                        }
                    }
                    "content_block_delta" => {
                        let index = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if let Some(delta) = val.get("delta") {
                            match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                                "text_delta" => {
                                    if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                        events.push(Ok(StreamEvent::TextDelta(t.to_owned())));
                                    }
                                }
                                "thinking_delta" => {
                                    if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                                        events.push(Ok(StreamEvent::ReasoningDelta(t.to_owned())));
                                    }
                                }
                                "input_json_delta" => {
                                    if let Some(p) =
                                        delta.get("partial_json").and_then(Value::as_str)
                                    {
                                        events.push(Ok(StreamEvent::ToolCallDelta {
                                            index,
                                            id: None,
                                            name: None,
                                            args_delta: p.to_owned(),
                                        }));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    "message_delta" => {
                        if let Some(out) = val
                            .get("usage")
                            .and_then(|u| u.get("output_tokens"))
                            .and_then(Value::as_u64)
                        {
                            events.push(Ok(StreamEvent::Usage(Usage {
                                input_tokens: 0,
                                output_tokens: out,
                            })));
                        }
                        if let Some(sr) = val
                            .get("delta")
                            .and_then(|d| d.get("stop_reason"))
                            .and_then(Value::as_str)
                        {
                            let stop_reason = match sr {
                                "end_turn" | "stop_sequence" => StopReason::EndTurn,
                                "tool_use" => StopReason::ToolUse,
                                "max_tokens" => StopReason::MaxTokens,
                                other => StopReason::Other(other.to_owned()),
                            };
                            events.push(Ok(StreamEvent::Done { stop_reason }));
                        }
                    }
                    "error" => {
                        let msg = val
                            .get("error")
                            .and_then(|e| e.get("message"))
                            .and_then(Value::as_str)
                            .unwrap_or(data);
                        events.push(Err(LlmError::Api {
                            status: 0,
                            body: msg.to_owned(),
                        }));
                    }
                    _ => {}
                }
            }
        }
        futures::stream::iter(events)
    });

    Box::pin(stream)
}
