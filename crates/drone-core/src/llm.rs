use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use futures::stream::{self, BoxStream};
use rutis::{Ctx, Plugin};
use tokio_util::sync::CancellationToken;

use crate::error::LlmError;
use crate::types::{LlmRequest, StopReason, StreamEvent, Usage};

pub trait LlmProvider: Send + Sync {
    fn provider_name(&self) -> &str;
    fn model_id(&self) -> &str;

    fn stream<'a>(
        &'a self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>;
}

/// A deterministic, scripted LLM provider for unit and integration tests.
#[derive(Debug, Default)]
pub struct ScriptedLlm {
    model: String,
    turns: Mutex<VecDeque<Vec<Result<StreamEvent, LlmError>>>>,
    recorded_requests: Mutex<Vec<LlmRequest>>,
}

impl ScriptedLlm {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            turns: Mutex::new(VecDeque::new()),
            recorded_requests: Mutex::new(Vec::new()),
        }
    }

    pub fn push_events(&self, events: Vec<Result<StreamEvent, LlmError>>) {
        self.turns.lock().expect("scripted llm lock").push_back(events);
    }

    pub fn push_text(&self, text: impl Into<String>) {
        self.push_events(vec![
            Ok(StreamEvent::TextDelta(text.into())),
            Ok(StreamEvent::Usage(Usage {
                input_tokens: 10,
                output_tokens: 5,
            })),
            Ok(StreamEvent::Done {
                stop_reason: StopReason::EndTurn,
            }),
        ]);
    }

    pub fn push_tool_call(
        &self,
        id: impl Into<String>,
        name: impl Into<String>,
        args_json: impl Into<String>,
    ) {
        self.push_events(vec![
            Ok(StreamEvent::ToolCallDelta {
                index: 0,
                id: Some(id.into()),
                name: Some(name.into()),
                args_delta: args_json.into(),
            }),
            Ok(StreamEvent::Usage(Usage {
                input_tokens: 12,
                output_tokens: 8,
            })),
            Ok(StreamEvent::Done {
                stop_reason: StopReason::ToolUse,
            }),
        ]);
    }

    pub fn recorded_requests(&self) -> Vec<LlmRequest> {
        self.recorded_requests
            .lock()
            .expect("scripted llm lock")
            .clone()
    }
}

impl LlmProvider for ScriptedLlm {
    fn provider_name(&self) -> &str {
        "scripted"
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn stream<'a>(
        &'a self,
        req: LlmRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            self.recorded_requests
                .lock()
                .expect("scripted llm lock")
                .push(req);
            let events = self
                .turns
                .lock()
                .expect("scripted llm lock")
                .pop_front()
                .ok_or_else(|| LlmError::Other("scripted llm has no more turns".into()))?;
            let s: BoxStream<'static, Result<StreamEvent, LlmError>> = Box::pin(stream::iter(events));
            Ok(s)
        })
    }
}

/// Plugin wrapper that provides a `ScriptedLlm` as `Arc<dyn LlmProvider>`.
pub struct ScriptedLlmPlugin {
    llm: Arc<ScriptedLlm>,
}

impl ScriptedLlmPlugin {
    pub fn new(llm: Arc<ScriptedLlm>) -> Self {
        Self { llm }
    }
}

impl Plugin for ScriptedLlmPlugin {
    type Deps = ();

    async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
        let provider: Arc<dyn LlmProvider> = self.llm.clone();
        ctx.provide_as::<dyn LlmProvider>(provider)?;
        Ok(())
    }
}
