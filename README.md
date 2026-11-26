# rutis-pi

基于 [rutis](https://github.com/arcships/rutis)（Cordis 的 Rust 实现）构建的轻量级、插件优先 Coding Agent。

核心设计参考 Pi Agent 的极简思路，并将所有外围能力（内置工具、规则文件自动注入、Skills、MCP 客户端、Ratatui TUI）全部封装为可独立挂载与热卸载的 `rutis::Plugin`。

## 架构概览

```text
rutis-pi (CLI + TOML 配置装配 + -p 单次模式)
 ├── rutis-pi-core    核心类型、ToolRegistry（register_scoped 自动卸载）、Session（JSONL）、事件与 Waterfall、AgentDriverPlugin
 ├── rutis-pi-llm     OpenAI-compatible & Anthropic Messages 双协议轻量 SSE 流式客户端（LlmPlugin）
 ├── rutis-pi-tools   四内置工具：read / write / edit / bash（BuiltinToolsPlugin）
 ├── rutis-pi-rules   规则文件自动发现与 AgentPreStep waterfall 注入（RulesPlugin）
 ├── rutis-pi-skills  SKILL.md 目录注入 + 按需加载 skill 工具（SkillsPlugin）
 ├── rutis-pi-mcp     基于官方 rmcp 的 MCP 客户端：Stdio + Streamable HTTP，每 Server 独立 Fiber 隔离（McpPlugin）
 └── rutis-pi-tui     基于 Ratatui 的交互式终端界面（TuiPlugin）
```

### 插件生命周期与扩展点

- **Scoped 工具注册**：`ToolRegistry::register_scoped(ctx, handler)` 将工具绑定到插件 `Ctx` 的 `ctx.effect`，插件 `fiber.dispose()` 时自动注销。
- **Prompt 管道**：`AgentPreStep` 是 `rutis` waterfall 事件。`RulesPlugin` 与 `SkillsPlugin` 分别订阅该事件向 `system_blocks` 注入 `<rule_file>` 与 `<available_skills>`；卸载插件时监听器随之移除，注入即时撤销。
- **MCP 隔离**：`McpPlugin` 为每个配置的 MCP server 启动独立子插件（`McpServerPlugin`）Fiber；单个 server 启动或连接失败仅记录为 `Failed` 并发出 `PluginNotice`，不会阻塞或影响其他插件与主 Agent。

## 快速开始

### 构建与测试

```bash
cargo build --workspace
cargo test --workspace
```

### 配置

复制 [rutis-pi.example.toml](rutis-pi.example.toml) 到 `.rutis-pi/config.toml` 或 `~/.rutis-pi/config.toml`，或直接使用环境变量与命令行参数：

- 通用环境变量：`RUTIS_PI_BASE_URL`、`RUTIS_PI_API_KEY`、`RUTIS_PI_MODEL`
- 协议回退环境变量：`OPENAI_BASE_URL` / `OPENAI_API_KEY`、`ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY`

### 常用命令

```bash
# 查看已加载的插件、工具、规则、Skills 与 MCP 状态
cargo run -p rutis-pi -- --list-plugins

# 非交互单次执行（流式输出到 stdout，工具日志输出到 stderr）
cargo run -p rutis-pi -- -p "检查当前目录的 Cargo.toml"

# 指定 OpenAI-compatible 端点与模型
cargo run -p rutis-pi -- \
  --provider openai \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini \
  -p "你好"

# 按需禁用任意插件
cargo run -p rutis-pi -- --no-mcp --no-skills --list-plugins

# 启动交互式 Ratatui TUI
cargo run -p rutis-pi
```

### TUI 斜杠命令

- `/help`：显示帮助
- `/tools`：列出当前注册的所有工具及来源（`builtin` / `skill` / `mcp:<server>`）
- `/rules`：列出当前自动注入的规则文件
- `/skills`：列出已发现的 Skills
- `/mcp`：查看各 MCP server 连接状态与导出工具
- `/clear`：清空当前会话历史
- `/quit`：退出（运行中按 `Esc` 取消当前轮次）

## 插件发现规则

- **RulesPlugin**：按全局 `~/.rutis-pi/AGENTS.md` → Git 根目录到当前目录祖先链中的 `AGENTS.md` / `CLAUDE.md` / `SYSTEM.md` → `.rutis-pi/rules/*.md` → `extra_paths` 顺序发现，去重并按字节预算截断。
- **SkillsPlugin**：扫描 `~/.rutis-pi/skills`、`.agents/skills`、`.rutis-pi/skills` 及 `extra_dirs` 下包含 YAML frontmatter（`name` / `description`）的 `SKILL.md`，在系统提示中注入目录摘要，并通过 `skill` 工具按需读取全文。
- **McpPlugin**：支持 `stdio` 与 `streamable_http` 两种传输协议，工具以 `mcp__{server}__{tool}`（或自定义 `tool_prefix`）注册到 `ToolRegistry`。
