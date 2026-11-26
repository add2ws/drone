use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::StreamExt;
use rutis::host::CtxHost;
use rutis::{Ctx, Plugin};
use serde_json::Value;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::events::{
    AgentErrorEvent, AgentPreStep, AgentReasoningDelta, AgentStepStart, AgentTextDelta,
    AgentToolCall, AgentToolResult, AgentTurnEnd, AgentTurnStart, PreStepPayload, ToolPostExecute,
    ToolPreDecision, ToolPreExecute,
};
use crate::llm::LlmProvider;
use crate::session::{Session, SessionSnapshot};
use crate::tool::ToolRegistry;
use crate::types::{
    ContentPart, LlmRequest, Message, Role, StopReason, StreamEvent, SystemBlock, ToolOutput,
    Usage,
};

#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub steps: usize,
    pub stop_reason: StopReason,
    pub usage: Usage,
    pub final_text: String,
}

pub trait Agent: Send + Sync {
    fn followup(&self, input: String) -> BoxFuture<'_, Result<TurnOutcome, AgentError>>;
    fn cancel(&self);
    fn clear(&self) -> BoxFuture<'_, ()>;
    fn snapshot(&self) -> BoxFuture<'_, SessionSnapshot>;
    fn model_info(&self) -> (String, String);
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub cwd: PathBuf,
    pub max_steps: usize,
    pub base_system_prompt: Option<String>,
    pub session_path: Option<PathBuf>,
    pub tool_timeout: Duration,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            max_steps: 32,
            base_system_prompt: None,
            session_path: None,
            tool_timeout: Duration::from_secs(120),
        }
    }
}

pub fn default_base_system_prompt(cwd: &std::path::Path) -> String {
    format!(
        "You are rutis-pi, a concise, pragmatic coding agent.\n\
         Working directory: {}\n\
         Guidelines:\n\
         - Inspect files before editing them.\n\
         - Prefer minimal, targeted edits and verify changes with tests or commands.\n\
         - Report errors honestly and concisely.",
        cwd.display()
    )
}

#[derive(Default)]
struct ToolCallAccumulator {
    id: String,
    name: String,
    args: String,
}

struct AgentDriver {
    ctx: Ctx,
    llm: Arc<dyn LlmProvider>,
    tools: Arc<ToolRegistry>,
    config: AgentConfig,
    session: Mutex<Session>,
    turn_lock: Mutex<()>,
    active_cancel: StdMutex<Option<CancellationToken>>,
}

impl AgentDriver {
    fn set_active_cancel(&self, token: Option<CancellationToken>) {
        *self.active_cancel.lock().expect("cancel lock") = token;
    }

    async fn run_turn(&self, user_input: String) -> Result<TurnOutcome, AgentError> {
        let _turn_guard = self.turn_lock.lock().await;

        let fiber_token = self.ctx.cancellation_token();
        let turn_token = fiber_token.child_token();
        self.set_active_cancel(Some(turn_token.clone()));

        let res = self.run_turn_inner(user_input, turn_token).await;
        self.set_active_cancel(None);

        if let Err(ref err) = res {
            let sid = self.session.lock().await.id().to_owned();
            let _ = self.ctx.emit(AgentErrorEvent {
                session_id: sid,
                message: err.to_string(),
            });
        }
        res
    }

    async fn run_turn_inner(
        &self,
        user_input: String,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome, AgentError> {
        let session_id = {
            let mut sess = self.session.lock().await;
            sess.push_message(Message::user(user_input.clone()))?;
            sess.id().to_owned()
        };

        let _ = self.ctx.emit(AgentTurnStart {
            session_id: session_id.clone(),
            user_input,
        });

        let mut total_turn_usage = Usage::default();
        let mut last_text = String::new();

        for step in 1..=self.config.max_steps {
            if cancel.is_cancelled() {
                let outcome = TurnOutcome {
                    steps: step - 1,
                    stop_reason: StopReason::Cancelled,
                    usage: total_turn_usage,
                    final_text: last_text,
                };
                self.emit_turn_end(&session_id, &outcome);
                return Err(AgentError::Cancelled);
            }

            let _ = self.ctx.emit(AgentStepStart {
                session_id: session_id.clone(),
                step,
            });

            // Assemble base system prompt & current tool specs, then run AgentPreStep waterfall.
            let base_prompt = self
                .config
                .base_system_prompt
                .clone()
                .unwrap_or_else(|| default_base_system_prompt(&self.config.cwd));
            let base_payload = PreStepPayload {
                system_blocks: vec![SystemBlock::new("core", base_prompt)],
                tools: self.tools.specs(),
                abort_reason: None,
            };

            let payload = self
                .ctx
                .waterfall(AgentPreStep {
                    session_id: session_id.clone(),
                    step,
                })
                .terminal(move |_| async move { Ok(Some(base_payload)) })
                .await?
                .unwrap_or_default();

            if let Some(reason) = payload.abort_reason {
                return Err(AgentError::Aborted(reason));
            }

            let messages = { self.session.lock().await.messages().to_vec() };
            let req = LlmRequest {
                system_blocks: payload.system_blocks,
                messages,
                tools: payload.tools,
            };

            let mut stream = self.llm.stream(req, cancel.clone()).await?;

            let mut text_buf = String::new();
            let mut reasoning_buf = String::new();
            let mut tool_calls: BTreeMap<usize, ToolCallAccumulator> = BTreeMap::new();
            let mut step_usage = Usage::default();
            let mut stop_reason = StopReason::EndTurn;

            loop {
                let next_item = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        let outcome = TurnOutcome {
                            steps: step,
                            stop_reason: StopReason::Cancelled,
                            usage: total_turn_usage,
                            final_text: last_text,
                        };
                        self.emit_turn_end(&session_id, &outcome);
                        return Err(AgentError::Cancelled);
                    }
                    item = stream.next() => item,
                };

                let Some(item) = next_item else {
                    break;
                };

                match item? {
                    StreamEvent::TextDelta(delta) => {
                        if !delta.is_empty() {
                            text_buf.push_str(&delta);
                            let _ = self.ctx.emit(AgentTextDelta {
                                session_id: session_id.clone(),
                                step,
                                delta,
                            });
                        }
                    }
                    StreamEvent::ReasoningDelta(delta) => {
                        if !delta.is_empty() {
                            reasoning_buf.push_str(&delta);
                            let _ = self.ctx.emit(AgentReasoningDelta {
                                session_id: session_id.clone(),
                                step,
                                delta,
                            });
                        }
                    }
                    StreamEvent::ToolCallDelta {
                        index,
                        id,
                        name,
                        args_delta,
                    } => {
                        let acc = tool_calls.entry(index).or_default();
                        if let Some(id) = id {
                            acc.id = id;
                        }
                        if let Some(name) = name {
                            acc.name = name;
                        }
                        acc.args.push_str(&args_delta);
                    }
                    StreamEvent::Usage(u) => {
                        step_usage += u;
                    }
                    StreamEvent::Done { stop_reason: sr } => {
                        stop_reason = sr;
                    }
                }
            }

            total_turn_usage += step_usage;
            {
                let mut sess = self.session.lock().await;
                sess.add_usage(step_usage)?;
            }

            // Build assistant message parts
            let mut parts = Vec::new();
            if !reasoning_buf.is_empty() {
                parts.push(ContentPart::Reasoning {
                    text: reasoning_buf,
                });
            }
            if !text_buf.is_empty() {
                last_text = text_buf.clone();
                parts.push(ContentPart::Text { text: text_buf });
            }

            let mut parsed_calls: Vec<(String, String, Value)> = Vec::new();
            for (idx, acc) in tool_calls {
                let id = if acc.id.is_empty() {
                    format!("call_{step}_{idx}")
                } else {
                    acc.id
                };
                let input: Value = if acc.args.trim().is_empty() {
                    Value::Object(Default::default())
                } else {
                    serde_json::from_str(&acc.args)
                        .unwrap_or_else(|_| Value::String(acc.args.clone()))
                };
                parts.push(ContentPart::ToolUse {
                    id: id.clone(),
                    name: acc.name.clone(),
                    input: input.clone(),
                });
                parsed_calls.push((id, acc.name, input));
            }

            // If no tool calls, commit assistant message and finish turn.
            if parsed_calls.is_empty() {
                if !parts.is_empty() {
                    let mut sess = self.session.lock().await;
                    sess.push_message(Message {
                        role: Role::Assistant,
                        parts,
                    })?;
                }
                let outcome = TurnOutcome {
                    steps: step,
                    stop_reason,
                    usage: total_turn_usage,
                    final_text: last_text,
                };
                self.emit_turn_end(&session_id, &outcome);
                return Ok(outcome);
            }

            // Execute tool calls before committing to avoid dangling tool_use on cancel.
            let mut tool_result_msgs = Vec::with_capacity(parsed_calls.len());
            for (call_id, tool_name, call_input) in parsed_calls {
                if cancel.is_cancelled() {
                    let outcome = TurnOutcome {
                        steps: step,
                        stop_reason: StopReason::Cancelled,
                        usage: total_turn_usage,
                        final_text: last_text,
                    };
                    self.emit_turn_end(&session_id, &outcome);
                    return Err(AgentError::Cancelled);
                }

                let _ = self.ctx.emit(AgentToolCall {
                    session_id: session_id.clone(),
                    step,
                    id: call_id.clone(),
                    name: tool_name.clone(),
                    input: call_input.clone(),
                });

                let decision = self
                    .ctx
                    .waterfall(ToolPreExecute {
                        session_id: session_id.clone(),
                        step,
                        tool_use_id: call_id.clone(),
                        name: tool_name.clone(),
                        input: call_input.clone(),
                    })
                    .terminal(|_| async move { Ok(Some(ToolPreDecision::allow())) })
                    .await?
                    .unwrap_or_else(ToolPreDecision::allow);

                let raw_output = if !decision.allowed {
                    ToolOutput::err(format!(
                        "tool execution denied: {}",
                        decision.reason.unwrap_or_else(|| "blocked by policy".into())
                    ))
                } else {
                    let effective_input = decision.input_override.unwrap_or(call_input);
                    self.execute_tool(&tool_name, effective_input, cancel.clone())
                        .await
                };

                let post_out_default = raw_output.clone();
                let final_output = self
                    .ctx
                    .waterfall(ToolPostExecute {
                        session_id: session_id.clone(),
                        step,
                        tool_use_id: call_id.clone(),
                        name: tool_name.clone(),
                        output: raw_output,
                    })
                    .terminal(move |_| async move { Ok(Some(post_out_default)) })
                    .await?
                    .unwrap_or_else(|| ToolOutput::err("empty tool output"));

                let _ = self.ctx.emit(AgentToolResult {
                    session_id: session_id.clone(),
                    step,
                    id: call_id.clone(),
                    name: tool_name.clone(),
                    ok: final_output.ok,
                    content: final_output.content.clone(),
                });

                tool_result_msgs.push(Message::tool_result(call_id, tool_name, &final_output));
            }

            // Commit assistant tool_use message and all tool_result messages together.
            {
                let mut sess = self.session.lock().await;
                sess.push_message(Message {
                    role: Role::Assistant,
                    parts,
                })?;
                for tr in tool_result_msgs {
                    sess.push_message(tr)?;
                }
            }
        }

        Err(AgentError::MaxStepsReached(self.config.max_steps))
    }

    async fn execute_tool(
        &self,
        name: &str,
        input: Value,
        cancel: CancellationToken,
    ) -> ToolOutput {
        let Some(handler) = self.tools.get(name) else {
            return ToolOutput::err(format!("unknown tool: '{name}'"));
        };
        let timeout = self.config.tool_timeout;
        let handle = tokio::spawn(async move { handler.execute(input, cancel).await });

        match tokio::time::timeout(timeout, handle).await {
            Ok(Ok(out)) => out,
            Ok(Err(join_err)) => ToolOutput::err(format!("tool panicked: {join_err}")),
            Err(_) => ToolOutput::err(format!(
                "tool '{name}' timed out after {}s",
                timeout.as_secs()
            )),
        }
    }

    fn emit_turn_end(&self, session_id: &str, outcome: &TurnOutcome) {
        let _ = self.ctx.emit(AgentTurnEnd {
            session_id: session_id.to_owned(),
            steps: outcome.steps,
            stop_reason: outcome.stop_reason.clone(),
            usage: outcome.usage,
            final_text: outcome.final_text.clone(),
        });
    }
}

impl Agent for AgentDriver {
    fn followup(&self, input: String) -> BoxFuture<'_, Result<TurnOutcome, AgentError>> {
        Box::pin(self.run_turn(input))
    }

    fn cancel(&self) {
        if let Some(tok) = self.active_cancel.lock().expect("cancel lock").as_ref() {
            tok.cancel();
        }
    }

    fn clear(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            let _turn_guard = self.turn_lock.lock().await;
            self.session.lock().await.clear();
        })
    }

    fn snapshot(&self) -> BoxFuture<'_, SessionSnapshot> {
        Box::pin(async move { self.session.lock().await.snapshot() })
    }

    fn model_info(&self) -> (String, String) {
        (
            self.llm.provider_name().to_owned(),
            self.llm.model_id().to_owned(),
        )
    }
}

pub struct AgentDriverPlugin {
    config: AgentConfig,
}

impl AgentDriverPlugin {
    pub fn new(config: AgentConfig) -> Self {
        Self { config }
    }
}

impl Plugin for AgentDriverPlugin {
    type Deps = (Arc<dyn LlmProvider>, Arc<ToolRegistry>);

    async fn apply(&self, ctx: &Ctx, (llm, tools): Self::Deps) -> rutis::Result {
        let session = Session::new(self.config.session_path.clone()).map_err(|e| {
            rutis::Error::from(rutis::host::ErrorKind::Validation {
                issues: vec![e.to_string()],
            })
        })?;
        let driver = Arc::new(AgentDriver {
            ctx: ctx.clone(),
            llm,
            tools,
            config: self.config.clone(),
            session: Mutex::new(session),
            turn_lock: Mutex::new(()),
            active_cancel: StdMutex::new(None),
        });
        let agent: Arc<dyn Agent> = driver;
        ctx.provide_as::<dyn Agent>(agent)?;
        Ok(())
    }
}
