use rutis::Event;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::{StopReason, SystemBlock, ToolOutput, ToolSpec, Usage};

// ── Notification Events (emit) ───────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTurnStart {
    pub session_id: String,
    pub user_input: String,
}

impl Event for AgentTurnStart {
    const NAME: &'static str = "agent/turn_start";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepStart {
    pub session_id: String,
    pub step: usize,
}

impl Event for AgentStepStart {
    const NAME: &'static str = "agent/step_start";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTextDelta {
    pub session_id: String,
    pub step: usize,
    pub delta: String,
}

impl Event for AgentTextDelta {
    const NAME: &'static str = "agent/text_delta";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentReasoningDelta {
    pub session_id: String,
    pub step: usize,
    pub delta: String,
}

impl Event for AgentReasoningDelta {
    const NAME: &'static str = "agent/reasoning_delta";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentToolCall {
    pub session_id: String,
    pub step: usize,
    pub id: String,
    pub name: String,
    pub input: Value,
}

impl Event for AgentToolCall {
    const NAME: &'static str = "agent/tool_call";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentToolResult {
    pub session_id: String,
    pub step: usize,
    pub id: String,
    pub name: String,
    pub ok: bool,
    pub content: String,
}

impl Event for AgentToolResult {
    const NAME: &'static str = "agent/tool_result";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTurnEnd {
    pub session_id: String,
    pub steps: usize,
    pub stop_reason: StopReason,
    pub usage: Usage,
    pub final_text: String,
}

impl Event for AgentTurnEnd {
    const NAME: &'static str = "agent/turn_end";
    type Value = ();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentErrorEvent {
    pub session_id: String,
    pub message: String,
}

impl Event for AgentErrorEvent {
    const NAME: &'static str = "agent/error";
    type Value = ();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NoticeLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginNotice {
    pub plugin: String,
    pub level: NoticeLevel,
    pub message: String,
}

impl Event for PluginNotice {
    const NAME: &'static str = "agent/plugin_notice";
    type Value = ();
}

// ── Waterfall Interception Events ────────────────────────────────

/// Payload passed through `AgentPreStep` waterfall.
/// Plugins call `let mut p = call.next().await?.unwrap_or_default();` and append
/// `system_blocks`, filter `tools`, or set `abort_reason`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreStepPayload {
    pub system_blocks: Vec<SystemBlock>,
    pub tools: Vec<ToolSpec>,
    pub abort_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPreStep {
    pub session_id: String,
    pub step: usize,
}

impl Event for AgentPreStep {
    const NAME: &'static str = "agent/pre_step";
    type Value = PreStepPayload;
}

/// Decision returned by `ToolPreExecute` waterfall.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPreDecision {
    pub allowed: bool,
    pub reason: Option<String>,
    pub input_override: Option<Value>,
}

impl ToolPreDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            reason: None,
            input_override: None,
        }
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            allowed: false,
            reason: Some(reason.into()),
            input_override: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPreExecute {
    pub session_id: String,
    pub step: usize,
    pub tool_use_id: String,
    pub name: String,
    pub input: Value,
}

impl Event for ToolPreExecute {
    const NAME: &'static str = "agent/tool_pre_execute";
    type Value = ToolPreDecision;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPostExecute {
    pub session_id: String,
    pub step: usize,
    pub tool_use_id: String,
    pub name: String,
    pub output: ToolOutput,
}

impl Event for ToolPostExecute {
    const NAME: &'static str = "agent/tool_post_execute";
    type Value = ToolOutput;
}
