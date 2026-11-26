//! rutis-pi-core: minimal agent kernel built on rutis.

pub mod agent;
pub mod error;
pub mod events;
pub mod llm;
pub mod session;
pub mod tool;
pub mod types;

pub use agent::{Agent, AgentConfig, AgentDriverPlugin, TurnOutcome, default_base_system_prompt};
pub use error::{AgentError, LlmError};
pub use events::{
    AgentErrorEvent, AgentPreStep, AgentReasoningDelta, AgentStepStart, AgentTextDelta,
    AgentToolCall, AgentToolResult, AgentTurnEnd, AgentTurnStart, NoticeLevel, PluginNotice,
    PreStepPayload, ToolPostExecute, ToolPreDecision, ToolPreExecute,
};
pub use llm::{LlmProvider, ScriptedLlm, ScriptedLlmPlugin};
pub use session::{Session, SessionSnapshot};
pub use tool::{ToolHandler, ToolInfo, ToolRegistry, ToolRegistryPlugin, ToolSource};
pub use types::{
    ContentPart, LlmRequest, Message, Role, StopReason, StreamEvent, SystemBlock, ToolOutput,
    ToolSpec, Usage,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::future::BoxFuture;
    use rutis::host::CtxHost;
    use rutis::{Ctx, Plugin};
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;

    use super::*;

    struct EchoTool;

    impl ToolHandler for EchoTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: "echo text".into(),
                input_schema: json!({"type": "object", "properties": {"msg": {"type": "string"}}}),
            }
        }

        fn execute<'a>(
            &'a self,
            input: Value,
            _cancel: CancellationToken,
        ) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async move {
                let msg = input
                    .get("msg")
                    .and_then(Value::as_str)
                    .unwrap_or("empty");
                ToolOutput::ok(format!("echo:{msg}"))
            })
        }
    }

    struct EchoToolPlugin;
    impl Plugin for EchoToolPlugin {
        type Deps = Arc<ToolRegistry>;
        async fn apply(&self, ctx: &Ctx, reg: Arc<ToolRegistry>) -> rutis::Result {
            reg.register_scoped(ctx, Arc::new(EchoTool))?;
            Ok(())
        }
    }

    struct ExtraPromptPlugin;
    impl Plugin for ExtraPromptPlugin {
        type Deps = ();
        async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
            ctx.on::<AgentPreStep>(|_event, call| async move {
                let mut payload = call.next().await?.unwrap_or_default();
                payload
                    .system_blocks
                    .push(SystemBlock::new("extra", "ALWAYS BE HELPFUL"));
                Ok(Some(payload))
            })?;
            Ok(())
        }
    }

    #[tokio::test]
    async fn core_react_loop_and_dispose_withdraws_tool_and_prompt() {
        let root = Ctx::root().unwrap();
        let llm = Arc::new(ScriptedLlm::new("test-model"));
        llm.push_tool_call("c1", "echo", r#"{"msg":"hi"}"#);
        llm.push_text("done!");
        llm.push_text("after dispose");

        let t = std::time::Duration::from_secs(5);
        root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
        root.plugin(ScriptedLlmPlugin::new(llm.clone()))
            .running(t)
            .await
            .unwrap();
        let tool_fiber = root.plugin(EchoToolPlugin);
        tool_fiber.running(t).await.unwrap();
        let prompt_fiber = root.plugin(ExtraPromptPlugin);
        prompt_fiber.running(t).await.unwrap();
        root.plugin(AgentDriverPlugin::new(AgentConfig::default()))
            .running(t)
            .await
            .unwrap();

        let agent = root.get::<dyn Agent>().expect("agent service");
        let outcome = agent.followup("say hi".into()).await.unwrap();
        assert_eq!(outcome.final_text, "done!");
        assert_eq!(outcome.steps, 2);

        let reqs = llm.recorded_requests();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].combined_system_prompt().contains("ALWAYS BE HELPFUL"));
        assert_eq!(reqs[0].tools.len(), 1);
        assert_eq!(reqs[0].tools[0].name, "echo");

        // Dispose both plugins and verify zero residue on next turn.
        tool_fiber.dispose().await.unwrap();
        prompt_fiber.dispose().await.unwrap();

        let outcome2 = agent.followup("again".into()).await.unwrap();
        assert_eq!(outcome2.final_text, "after dispose");
        let reqs = llm.recorded_requests();
        assert_eq!(reqs.len(), 3);
        assert!(!reqs[2].combined_system_prompt().contains("ALWAYS BE HELPFUL"));
        assert!(reqs[2].tools.is_empty());

        root.shutdown().await.unwrap();
    }
}
