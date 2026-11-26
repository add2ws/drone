use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use rutis::Ctx;
use rutis::host::CtxHost;
use rutis_pi_core::{
    Agent, AgentConfig, AgentDriverPlugin, ScriptedLlm, ScriptedLlmPlugin, Session, ToolRegistry,
    ToolRegistryPlugin,
};
use rutis_pi_mcp::{
    McpConfig, McpPlugin, McpServerConfig, McpServerState, McpService, McpTransportConfig,
};
use rutis_pi_rules::{RulesConfig, RulesPlugin};
use rutis_pi_skills::{SkillsConfig, SkillsPlugin};
use rutis_pi_tools::{BuiltinToolsPlugin, ToolsConfig};
use tempfile::TempDir;

#[tokio::test]
async fn end_to_end_all_plugins_and_hot_dispose() {
    let dir = TempDir::new().unwrap();
    let cwd = dir.path().to_path_buf();

    // 1. Seed a rule file and a skill in the workspace
    std::fs::write(
        cwd.join("AGENTS.md"),
        "RULE_SENTINEL: Always verify files with read after write.\n",
    )
    .unwrap();

    let skill_dir = cwd.join(".rutis-pi").join("skills").join("greet");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: greet\ndescription: Produce a standardized greeting file\n---\n\n# Greet Skill\nSKILL_BODY_SENTINEL: Write 'hello from rutis-pi' to out.txt.\n",
    )
    .unwrap();

    let session_path = cwd.join(".rutis-pi").join("session.jsonl");

    // 2. Prepare deterministic multi-step LLM responses:
    //    step 1: call `skill` tool to load `greet`
    //    step 2: call `write` tool to create `out.txt`
    //    step 3: call `read` tool to verify `out.txt`
    //    step 4: finish with text
    let llm = Arc::new(ScriptedLlm::new("test-model"));
    llm.push_tool_call("c1", "skill", r#"{"name":"greet"}"#);
    llm.push_tool_call(
        "c2",
        "write",
        r#"{"path":"out.txt","content":"hello from rutis-pi\n"}"#,
    );
    llm.push_tool_call("c3", "read", r#"{"path":"out.txt"}"#);
    llm.push_text("All done: verified out.txt.");

    // 3. Boot rutis container with every plugin independently mounted
    let root = Ctx::root().unwrap();
    let t = Duration::from_secs(10);

    root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
    root.plugin(ScriptedLlmPlugin::new(llm.clone()))
        .running(t)
        .await
        .unwrap();

    let tools_fiber = root.plugin(BuiltinToolsPlugin::new(ToolsConfig {
        cwd: cwd.clone(),
        ..Default::default()
    }));
    tools_fiber.running(t).await.unwrap();

    let rules_fiber = root.plugin(RulesPlugin::new(RulesConfig {
        cwd: cwd.clone(),
        include_global: false,
        ..Default::default()
    }));
    rules_fiber.running(t).await.unwrap();

    let skills_fiber = root.plugin(SkillsPlugin::new(SkillsConfig {
        cwd: cwd.clone(),
        include_global: false,
        ..Default::default()
    }));
    skills_fiber.running(t).await.unwrap();

    root.plugin(AgentDriverPlugin::new(AgentConfig {
        cwd: cwd.clone(),
        session_path: Some(session_path.clone()),
        ..Default::default()
    }))
    .running(t)
    .await
    .unwrap();

    // Verify all tools are registered (4 builtin + 1 skill)
    let reg = root.get::<ToolRegistry>().unwrap();
    for expected in ["read", "write", "edit", "bash", "skill"] {
        assert!(
            reg.get(expected).is_some(),
            "expected tool `{expected}` to be registered"
        );
    }

    // 4. Execute a full turn
    let agent = root.get::<dyn Agent>().unwrap();
    let outcome = agent.followup("Run the greet skill".into()).await.unwrap();
    assert_eq!(outcome.final_text, "All done: verified out.txt.");
    assert_eq!(outcome.steps, 4);

    // Verify file side effect
    assert_eq!(
        std::fs::read_to_string(cwd.join("out.txt")).unwrap(),
        "hello from rutis-pi\n"
    );

    // Verify recorded LLM requests saw both rule injection and skills catalog
    let reqs = llm.recorded_requests();
    assert_eq!(reqs.len(), 4);
    let combined_system: String = reqs[0]
        .system_blocks
        .iter()
        .map(|b| b.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        combined_system.contains("RULE_SENTINEL"),
        "expected rule content in system blocks"
    );
    assert!(
        combined_system.contains("<available_skills>"),
        "expected skills catalog in system blocks"
    );
    assert!(
        combined_system.contains("greet"),
        "expected greet skill in catalog"
    );

    // Verify step 2 saw the loaded skill body in tool result message
    let req2_json = serde_json::to_string(&reqs[1].messages).unwrap();
    assert!(
        req2_json.contains("SKILL_BODY_SENTINEL"),
        "expected loaded skill body in follow-up messages"
    );

    // Verify JSONL session persisted
    let reloaded = Session::new(Some(session_path)).unwrap();
    assert!(reloaded.messages().len() >= 7);

    // 5. Hot-dispose RulesPlugin, SkillsPlugin, BuiltinToolsPlugin independently
    rules_fiber.dispose().await.unwrap();
    skills_fiber.dispose().await.unwrap();
    tools_fiber.dispose().await.unwrap();

    assert_eq!(
        reg.len(),
        0,
        "all scoped tools should be unregistered on dispose"
    );

    // Run another turn after disposal: rules & skills must no longer be injected
    llm.push_text("Clean turn after plugin disposal.");
    let outcome2 = agent.followup("Ping after dispose".into()).await.unwrap();
    assert_eq!(outcome2.final_text, "Clean turn after plugin disposal.");

    let reqs_after = llm.recorded_requests();
    let last_system: String = reqs_after
        .last()
        .unwrap()
        .system_blocks
        .iter()
        .map(|b| b.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !last_system.contains("RULE_SENTINEL"),
        "rules should not be injected after RulesPlugin disposal"
    );
    assert!(
        !last_system.contains("<available_skills>"),
        "skills catalog should not be injected after SkillsPlugin disposal"
    );

    root.shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_plugin_isolates_failing_server_without_breaking_agent() {
    let dir = TempDir::new().unwrap();
    let cwd = dir.path().to_path_buf();

    let cfg = McpConfig {
        servers: vec![McpServerConfig {
            name: "broken_stdio".to_owned(),
            enabled: true,
            tool_prefix: None,
            transport: McpTransportConfig::Stdio {
                command: "/nonexistent/rutis-pi-mcp-binary".to_owned(),
                args: vec![],
                env: HashMap::new(),
                cwd: None,
            },
        }],
        ..Default::default()
    };

    let llm = Arc::new(ScriptedLlm::new("test-model"));
    llm.push_text("Agent still works despite broken MCP server.");

    let root = Ctx::root().unwrap();
    let t = Duration::from_secs(10);

    root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
    root.plugin(ScriptedLlmPlugin::new(llm))
        .running(t)
        .await
        .unwrap();
    root.plugin(McpPlugin::new(cfg)).running(t).await.unwrap();
    root.plugin(AgentDriverPlugin::new(AgentConfig {
        cwd,
        ..Default::default()
    }))
    .running(t)
    .await
    .unwrap();

    // McpService records the server as Failed, without crashing boot
    let mcp = root.get::<McpService>().unwrap();
    let list = mcp.list();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].name, "broken_stdio");
    assert!(
        matches!(list[0].state, McpServerState::Failed { .. }),
        "expected Failed state, got {:?}",
        list[0].state
    );

    // Agent still runs normally
    let agent = root.get::<dyn Agent>().unwrap();
    let outcome = agent.followup("Hello".into()).await.unwrap();
    assert_eq!(
        outcome.final_text,
        "Agent still works despite broken MCP server."
    );

    root.shutdown().await.unwrap();
}
