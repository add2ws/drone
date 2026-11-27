mod config;

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, ValueEnum};
use config::AppConfig;
use rutis::Ctx;
use rutis::host::CtxHost;
use drone_core::{
    Agent, AgentConfig, AgentDriverPlugin, AgentErrorEvent, AgentTextDelta, AgentToolCall,
    AgentToolResult, NoticeLevel, PluginNotice, ToolRegistry, ToolRegistryPlugin,
};
use drone_llm::{LlmPlugin, Protocol};
use drone_mcp::{McpPlugin, McpServerState, McpService};
use drone_rules::{RulesPlugin, RulesService};
use drone_skills::{SkillsPlugin, SkillsService};
use drone_tools::{BuiltinToolsPlugin, ToolsConfig};
use drone_tui::{TuiMeta, TuiPlugin, run_tui};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliProtocol {
    Openai,
    Anthropic,
}

impl From<CliProtocol> for Protocol {
    fn from(value: CliProtocol) -> Self {
        match value {
            CliProtocol::Openai => Protocol::OpenAi,
            CliProtocol::Anthropic => Protocol::Anthropic,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "drone",
    version,
    about = "Lightweight plugin-first coding agent built on rutis"
)]
struct Cli {
    /// Run a single non-interactive prompt and print output to stdout
    #[arg(short = 'p', long = "print")]
    print: Option<String>,

    /// Path to TOML config file (defaults to .drone/config.toml or ~/.drone/config.toml)
    #[arg(short = 'c', long = "config")]
    config: Option<PathBuf>,

    /// Working directory
    #[arg(long = "cwd")]
    cwd: Option<PathBuf>,

    /// LLM wire protocol (openai or anthropic)
    #[arg(long = "provider", value_enum)]
    provider: Option<CliProtocol>,

    /// LLM base URL
    #[arg(long = "base-url")]
    base_url: Option<String>,

    /// LLM API key
    #[arg(long = "api-key")]
    api_key: Option<String>,

    /// LLM model name
    #[arg(short = 'm', long = "model")]
    model: Option<String>,

    /// Optional JSONL session file path
    #[arg(long = "session")]
    session: Option<PathBuf>,

    /// Disable builtin tools plugin (read/write/edit/bash)
    #[arg(long = "no-tools")]
    no_tools: bool,

    /// Disable automatic rule file injection plugin
    #[arg(long = "no-rules")]
    no_rules: bool,

    /// Disable skills plugin
    #[arg(long = "no-skills")]
    no_skills: bool,

    /// Disable MCP client plugin
    #[arg(long = "no-mcp")]
    no_mcp: bool,

    /// Print loaded plugins/tools/rules/skills/mcp status and exit
    #[arg(long = "list-plugins")]
    list_plugins: bool,
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let is_tui = cli.print.is_none() && !cli.list_plugins;

    if is_tui && std::env::var_os("RUST_LOG").is_none() {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("off"))
            .with_writer(io::sink)
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
            )
            .with_writer(io::stderr)
            .init();
    }

    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            let _ = io::stderr().flush();
            ExitCode::FAILURE
        }
    }
}

async fn shutdown_with_timeout(root: &Ctx) {
    let _ = tokio::time::timeout(Duration::from_secs(5), root.shutdown()).await;
}

async fn run(cli: Cli) -> Result<(), String> {
    let cwd = cli
        .cwd
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let (app_cfg, cfg_path) = AppConfig::load(cli.config.as_deref(), &cwd)?;

    let llm_cfg = app_cfg.resolve_llm(
        cli.provider.map(Into::into),
        cli.base_url,
        cli.api_key,
        cli.model,
    );

    let root = Ctx::root().map_err(|e| format!("failed to init rutis root: {e}"))?;
    let ready_timeout = Duration::from_secs(20);

    // 1. Core services
    root.plugin(ToolRegistryPlugin)
        .running(ready_timeout)
        .await
        .map_err(|e| format!("ToolRegistryPlugin failed: {e}"))?;
    root.plugin(LlmPlugin::new(llm_cfg.clone()))
        .running(ready_timeout)
        .await
        .map_err(|e| format!("LlmPlugin failed: {e}"))?;

    // 2. Optional feature plugins (all independently pluggable/disposable)
    if app_cfg.plugins.tools && !cli.no_tools {
        root.plugin(BuiltinToolsPlugin::new(ToolsConfig {
            cwd: cwd.clone(),
            bash_timeout: Duration::from_secs(app_cfg.agent.bash_timeout_secs),
        }))
        .running(ready_timeout)
        .await
        .map_err(|e| format!("BuiltinToolsPlugin failed: {e}"))?;
    }

    if app_cfg.plugins.rules && !cli.no_rules {
        root.plugin(RulesPlugin::new(app_cfg.rules.into_rules_config(cwd.clone())))
            .running(ready_timeout)
            .await
            .map_err(|e| format!("RulesPlugin failed: {e}"))?;
    }

    if app_cfg.plugins.skills && !cli.no_skills {
        root.plugin(SkillsPlugin::new(
            app_cfg.skills.into_skills_config(cwd.clone()),
        ))
        .running(ready_timeout)
        .await
        .map_err(|e| format!("SkillsPlugin failed: {e}"))?;
    }

    if app_cfg.plugins.mcp && !cli.no_mcp {
        root.plugin(McpPlugin::new(app_cfg.mcp))
            .running(ready_timeout)
            .await
            .map_err(|e| format!("McpPlugin failed: {e}"))?;
    }

    // 3. Agent driver
    let session_path = cli.session.or(app_cfg.agent.session_path);
    root.plugin(AgentDriverPlugin::new(AgentConfig {
        cwd: cwd.clone(),
        max_steps: app_cfg.agent.max_steps,
        base_system_prompt: app_cfg.agent.base_system_prompt,
        session_path,
        ..Default::default()
    }))
    .running(ready_timeout)
    .await
    .map_err(|e| format!("AgentDriverPlugin failed: {e}"))?;

    // Mode A: --list-plugins inspection
    if cli.list_plugins {
        print_plugin_inventory(&root, cfg_path.as_deref(), &llm_cfg.protocol.to_string(), &llm_cfg.model);
        let _ = io::stdout().flush();
        shutdown_with_timeout(&root).await;
        return Ok(());
    }

    // Mode B: -p / --print single-turn non-interactive mode
    if let Some(prompt) = cli.print {
        attach_print_listeners(&root)?;
        let agent = root
            .get::<dyn Agent>()
            .ok_or_else(|| "Agent service missing".to_owned())?;
        let res = agent.followup(prompt).await;
        println!();
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        shutdown_with_timeout(&root).await;
        res.map(|_| ()).map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Mode C: Interactive Ratatui TUI
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        shutdown_with_timeout(&root).await;
        return Err(
            "interactive TUI requires a TTY (stdin/stdout are not a terminal); use `-p \"<prompt>\"` for non-interactive mode"
                .to_owned(),
        );
    }

    root.plugin(TuiPlugin)
        .running(ready_timeout)
        .await
        .map_err(|e| format!("TuiPlugin failed: {e}"))?;

    let meta = TuiMeta {
        cwd,
        model: llm_cfg.model,
        provider: llm_cfg.protocol.to_string(),
    };
    let tui_res = run_tui(&root, meta).await;
    shutdown_with_timeout(&root).await;
    tui_res.map_err(|e| format!("TUI error: {e}"))
}

fn attach_print_listeners(root: &Ctx) -> Result<(), String> {
    root.on::<AgentTextDelta>(|e, _| {
        print!("{}", e.delta);
        let _ = io::stdout().flush();
        async { Ok(None) }
    })
    .map_err(|e| e.to_string())?;

    root.on::<AgentToolCall>(|e, _| {
        eprintln!("\n[tool] {} {}", e.name, e.input);
        async { Ok(None) }
    })
    .map_err(|e| e.to_string())?;

    root.on::<AgentToolResult>(|e, _| {
        let tag = if e.ok { "ok" } else { "err" };
        let preview: String = e.content.chars().take(160).collect();
        eprintln!("[{tag}] {}: {}", e.name, preview.replace('\n', " "));
        async { Ok(None) }
    })
    .map_err(|e| e.to_string())?;

    root.on::<AgentErrorEvent>(|e, _| {
        eprintln!("[error] {}", e.message);
        async { Ok(None) }
    })
    .map_err(|e| e.to_string())?;

    root.on::<PluginNotice>(|e, _| {
        let lvl = match e.level {
            NoticeLevel::Info => "info",
            NoticeLevel::Warn => "warn",
            NoticeLevel::Error => "error",
        };
        eprintln!("[{lvl}:{}] {}", e.plugin, e.message);
        async { Ok(None) }
    })
    .map_err(|e| e.to_string())?;

    Ok(())
}

fn print_plugin_inventory(
    root: &Ctx,
    cfg_path: Option<&std::path::Path>,
    provider: &str,
    model: &str,
) {
    println!("drone plugin inventory");
    println!(
        "config: {}",
        cfg_path
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(defaults)".into())
    );
    println!("llm: {provider}:{model}");

    if let Some(reg) = root.get::<ToolRegistry>() {
        println!("\nTools ({}):", reg.len());
        for info in reg.list_info() {
            println!("  - {} [{}]", info.name, info.source);
        }
    }

    if let Some(svc) = root.get::<RulesService>() {
        let rules = svc.list();
        println!("\nRulesPlugin: enabled ({} file(s))", rules.len());
        for r in rules {
            println!("  - {} ({} bytes)", r.display_path, r.content.len());
        }
    } else {
        println!("\nRulesPlugin: disabled");
    }

    if let Some(svc) = root.get::<SkillsService>() {
        let skills = svc.list();
        println!("\nSkillsPlugin: enabled ({} skill(s))", skills.len());
        for s in skills {
            println!("  - {}: {}", s.name, s.description);
        }
    } else {
        println!("\nSkillsPlugin: disabled");
    }

    if let Some(svc) = root.get::<McpService>() {
        let servers = svc.list();
        println!("\nMcpPlugin: enabled ({} server(s))", servers.len());
        for s in servers {
            let st = match s.state {
                McpServerState::Disabled => "disabled".into(),
                McpServerState::Connected { tools } => format!("connected ({} tools)", tools.len()),
                McpServerState::Failed { error } => format!("failed: {error}"),
            };
            println!("  - {}: {st}", s.name);
        }
    } else {
        println!("\nMcpPlugin: disabled");
    }
}
