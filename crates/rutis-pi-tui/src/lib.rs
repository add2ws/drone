//! rutis-pi-tui: Ratatui interactive terminal UI plugin for rutis-pi.

use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossterm::event::{Event as TermEvent, EventStream, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use rutis::{Ctx, Plugin};
use rutis_pi_core::{
    Agent, AgentErrorEvent, AgentReasoningDelta, AgentStepStart, AgentTextDelta, AgentToolCall,
    AgentToolResult, AgentTurnEnd, AgentTurnStart, NoticeLevel, PluginNotice, ToolRegistry, Usage,
};
use rutis_pi_mcp::{McpServerState, McpService};
use rutis_pi_rules::RulesService;
use rutis_pi_skills::SkillsService;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub enum UiEvent {
    TurnStart(String),
    StepStart(usize),
    TextDelta(String),
    ReasoningDelta(String),
    ToolCall { name: String, input: String },
    ToolResult { name: String, ok: bool, content: String },
    TurnEnd { usage: Usage },
    Error(String),
    Notice { plugin: String, level: NoticeLevel, message: String },
}

/// Service provided by `TuiPlugin` so the host binary can consume the event stream.
pub struct TuiBridge {
    rx: Mutex<Option<mpsc::UnboundedReceiver<UiEvent>>>,
}

impl TuiBridge {
    pub fn take_receiver(&self) -> Option<mpsc::UnboundedReceiver<UiEvent>> {
        self.rx.lock().unwrap().take()
    }
}

/// Rutis plugin that subscribes to all agent & plugin events and forwards them to the TUI.
pub struct TuiPlugin;

impl Plugin for TuiPlugin {
    type Deps = ();

    async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
        let (tx, rx) = mpsc::unbounded_channel();
        ctx.provide(TuiBridge {
            rx: Mutex::new(Some(rx)),
        })?;

        {
            let tx = tx.clone();
            ctx.on::<AgentTurnStart>(move |e, _| {
                let _ = tx.send(UiEvent::TurnStart(e.user_input.clone()));
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentStepStart>(move |e, _| {
                let _ = tx.send(UiEvent::StepStart(e.step));
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentTextDelta>(move |e, _| {
                let _ = tx.send(UiEvent::TextDelta(e.delta.clone()));
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentReasoningDelta>(move |e, _| {
                let _ = tx.send(UiEvent::ReasoningDelta(e.delta.clone()));
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentToolCall>(move |e, _| {
                let _ = tx.send(UiEvent::ToolCall {
                    name: e.name.clone(),
                    input: e.input.to_string(),
                });
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentToolResult>(move |e, _| {
                let _ = tx.send(UiEvent::ToolResult {
                    name: e.name.clone(),
                    ok: e.ok,
                    content: e.content.clone(),
                });
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentTurnEnd>(move |e, _| {
                let _ = tx.send(UiEvent::TurnEnd { usage: e.usage });
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<AgentErrorEvent>(move |e, _| {
                let _ = tx.send(UiEvent::Error(e.message.clone()));
                async { Ok(None) }
            })?;
        }
        {
            let tx = tx.clone();
            ctx.on::<PluginNotice>(move |e, _| {
                let _ = tx.send(UiEvent::Notice {
                    plugin: e.plugin.clone(),
                    level: e.level,
                    message: e.message.clone(),
                });
                async { Ok(None) }
            })?;
        }

        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct TuiMeta {
    pub cwd: PathBuf,
    pub model: String,
    pub provider: String,
}

#[derive(Debug, Clone)]
enum TranscriptItem {
    User(String),
    Reasoning(String),
    Assistant(String),
    ToolCall { name: String, input: String },
    ToolResult { name: String, ok: bool, content: String },
    System(String),
    Error(String),
}

struct AppState {
    meta: TuiMeta,
    items: Vec<TranscriptItem>,
    input: String,
    scroll: u16,
    follow_bottom: bool,
    busy: bool,
    status: String,
    total_usage: Usage,
}

impl AppState {
    fn new(meta: TuiMeta) -> Self {
        Self {
            meta,
            items: vec![TranscriptItem::System(
                "rutis-pi ready. Type a prompt or /help (/tools, /rules, /skills, /mcp, /clear, /quit). Esc cancels a running turn.".into(),
            )],
            input: String::new(),
            scroll: 0,
            follow_bottom: true,
            busy: false,
            status: "IDLE".into(),
            total_usage: Usage::default(),
        }
    }

    fn apply_ui_event(&mut self, ev: UiEvent) {
        match ev {
            UiEvent::TurnStart(_) => {
                self.busy = true;
                self.status = "THINKING".into();
            }
            UiEvent::StepStart(step) => {
                self.status = format!("STEP {step}");
            }
            UiEvent::ReasoningDelta(delta) => {
                if let Some(TranscriptItem::Reasoning(buf)) = self.items.last_mut() {
                    buf.push_str(&delta);
                } else {
                    self.items.push(TranscriptItem::Reasoning(delta));
                }
            }
            UiEvent::TextDelta(delta) => {
                if let Some(TranscriptItem::Assistant(buf)) = self.items.last_mut() {
                    buf.push_str(&delta);
                } else {
                    self.items.push(TranscriptItem::Assistant(delta));
                }
            }
            UiEvent::ToolCall { name, input } => {
                self.status = format!("TOOL: {name}");
                self.items.push(TranscriptItem::ToolCall { name, input });
            }
            UiEvent::ToolResult { name, ok, content } => {
                self.status = "THINKING".into();
                self.items.push(TranscriptItem::ToolResult { name, ok, content });
            }
            UiEvent::TurnEnd { usage } => {
                self.total_usage += usage;
                self.busy = false;
                self.status = "IDLE".into();
            }
            UiEvent::Error(msg) => {
                self.items.push(TranscriptItem::Error(msg));
                self.busy = false;
                self.status = "IDLE".into();
            }
            UiEvent::Notice {
                plugin,
                level,
                message,
            } => {
                let tag = match level {
                    NoticeLevel::Info => "info",
                    NoticeLevel::Warn => "warn",
                    NoticeLevel::Error => "error",
                };
                self.items.push(TranscriptItem::System(format!(
                    "[{tag}:{plugin}] {message}"
                )));
            }
        }
    }

    fn render_lines(&self) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        for item in &self.items {
            match item {
                TranscriptItem::User(text) => {
                    lines.push(Line::from(vec![
                        Span::styled(
                            "you> ",
                            Style::default()
                                .fg(Color::Cyan)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::raw(text.clone()),
                    ]));
                    lines.push(Line::raw(""));
                }
                TranscriptItem::Reasoning(text) => {
                    for (idx, l) in text.lines().enumerate() {
                        let prefix = if idx == 0 { "thinking: " } else { "          " };
                        lines.push(Line::from(Span::styled(
                            format!("{prefix}{l}"),
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        )));
                    }
                }
                TranscriptItem::Assistant(text) => {
                    for l in text.lines() {
                        lines.push(Line::raw(l.to_owned()));
                    }
                    lines.push(Line::raw(""));
                }
                TranscriptItem::ToolCall { name, input } => {
                    let preview = truncate_single_line(input, 120);
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("[tool] {name} "),
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(preview, Style::default().fg(Color::DarkGray)),
                    ]));
                }
                TranscriptItem::ToolResult { name, ok, content } => {
                    let (tag, color) = if *ok {
                        ("ok", Color::Green)
                    } else {
                        ("err", Color::Red)
                    };
                    let preview = truncate_single_line(content, 160);
                    lines.push(Line::from(vec![
                        Span::styled(format!("  [{tag}] {name}: "), Style::default().fg(color)),
                        Span::styled(preview, Style::default().fg(Color::Gray)),
                    ]));
                }
                TranscriptItem::System(msg) => {
                    for l in msg.lines() {
                        lines.push(Line::from(Span::styled(
                            l.to_owned(),
                            Style::default().fg(Color::Blue),
                        )));
                    }
                }
                TranscriptItem::Error(msg) => {
                    lines.push(Line::from(Span::styled(
                        format!("[error] {msg}"),
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )));
                }
            }
        }
        lines
    }
}

fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let single = s.replace('\n', " ↵ ");
    let mut chars = single.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}…")
    } else {
        taken
    }
}

fn handle_slash_command(cmd: &str, ctx: &Ctx, state: &mut AppState) -> SlashAction {
    match cmd.trim() {
        "/quit" | "/exit" => SlashAction::Quit,
        "/clear" => SlashAction::Clear,
        "/help" => {
            state.items.push(TranscriptItem::System(
                "Commands:\n  /tools  - list registered tools (builtin / skill / mcp)\n  /rules  - list auto-injected rule files\n  /skills - list discovered skills\n  /mcp    - list MCP server statuses\n  /clear  - reset conversation history\n  /quit   - exit\nShortcuts: Enter=send, Alt+Enter=newline, PgUp/PgDn=scroll, Esc=cancel turn, Ctrl+C=quit".into(),
            ));
            SlashAction::Handled
        }
        "/tools" => {
            if let Some(reg) = ctx.get::<ToolRegistry>() {
                let mut lines = vec![format!("Registered tools ({}):", reg.len())];
                for info in reg.list_info() {
                    lines.push(format!("  - {} [{}]", info.name, info.source));
                }
                state.items.push(TranscriptItem::System(lines.join("\n")));
            } else {
                state
                    .items
                    .push(TranscriptItem::System("ToolRegistry not mounted.".into()));
            }
            SlashAction::Handled
        }
        "/rules" => {
            if let Some(svc) = ctx.get::<RulesService>() {
                let list = svc.reload();
                if list.is_empty() {
                    state
                        .items
                        .push(TranscriptItem::System("No rule files discovered.".into()));
                } else {
                    let mut lines = vec![format!("Loaded rule files ({}):", list.len())];
                    for r in list {
                        lines.push(format!(
                            "  - {} ({} bytes{})",
                            r.display_path,
                            r.content.len(),
                            if r.truncated { ", truncated" } else { "" }
                        ));
                    }
                    state.items.push(TranscriptItem::System(lines.join("\n")));
                }
            } else {
                state
                    .items
                    .push(TranscriptItem::System("RulesPlugin is not mounted.".into()));
            }
            SlashAction::Handled
        }
        "/skills" => {
            if let Some(svc) = ctx.get::<SkillsService>() {
                let list = svc.reload();
                if list.is_empty() {
                    state
                        .items
                        .push(TranscriptItem::System("No skills discovered.".into()));
                } else {
                    let mut lines = vec![format!("Discovered skills ({}):", list.len())];
                    for s in list {
                        lines.push(format!("  - {}: {}", s.name, s.description));
                    }
                    state.items.push(TranscriptItem::System(lines.join("\n")));
                }
            } else {
                state
                    .items
                    .push(TranscriptItem::System("SkillsPlugin is not mounted.".into()));
            }
            SlashAction::Handled
        }
        "/mcp" => {
            if let Some(svc) = ctx.get::<McpService>() {
                let list = svc.list();
                if list.is_empty() {
                    state
                        .items
                        .push(TranscriptItem::System("No MCP servers configured.".into()));
                } else {
                    let mut lines = vec![format!("MCP servers ({}):", list.len())];
                    for s in list {
                        let st = match s.state {
                            McpServerState::Disabled => "disabled".into(),
                            McpServerState::Connected { tools } => {
                                format!("connected ({} tools)", tools.len())
                            }
                            McpServerState::Failed { error } => format!("failed: {error}"),
                        };
                        lines.push(format!("  - {}: {st}", s.name));
                    }
                    state.items.push(TranscriptItem::System(lines.join("\n")));
                }
            } else {
                state
                    .items
                    .push(TranscriptItem::System("McpPlugin is not mounted.".into()));
            }
            SlashAction::Handled
        }
        _ => SlashAction::NotSlash,
    }
}

enum SlashAction {
    Handled,
    Clear,
    Quit,
    NotSlash,
}

/// Run the interactive Ratatui event loop until the user quits.
pub async fn run_tui(ctx: &Ctx, meta: TuiMeta) -> io::Result<()> {
    let bridge = ctx
        .get::<TuiBridge>()
        .ok_or_else(|| io::Error::other("TuiPlugin is not mounted"))?;
    let mut ui_rx = bridge
        .take_receiver()
        .ok_or_else(|| io::Error::other("TuiBridge receiver already taken"))?;
    let agent: Arc<dyn Agent> = ctx
        .get::<dyn Agent>()
        .ok_or_else(|| io::Error::other("AgentDriverPlugin is not mounted"))?;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_loop(&mut terminal, ctx, agent, &mut ui_rx, meta).await;

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    res
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    ctx: &Ctx,
    agent: Arc<dyn Agent>,
    ui_rx: &mut mpsc::UnboundedReceiver<UiEvent>,
    meta: TuiMeta,
) -> io::Result<()> {
    let mut state = AppState::new(meta);
    let mut term_events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(50));

    loop {
        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Min(5),
                    Constraint::Length(4),
                ])
                .split(f.area());

            let header_text = format!(
                " rutis-pi | {}:{} | {} | {} | tokens: {}in/{}out ",
                state.meta.provider,
                state.meta.model,
                state.meta.cwd.display(),
                state.status,
                state.total_usage.input_tokens,
                state.total_usage.output_tokens,
            );
            let header = Paragraph::new(header_text)
                .style(Style::default().fg(Color::White))
                .block(Block::default().borders(Borders::ALL).title("Session"));
            f.render_widget(header, chunks[0]);

            let lines = state.render_lines();
            let view_height = chunks[1].height.saturating_sub(2);
            let total_lines = lines.len() as u16;
            let max_scroll = total_lines.saturating_sub(view_height);
            if state.follow_bottom {
                state.scroll = max_scroll;
            } else {
                state.scroll = state.scroll.min(max_scroll);
            }

            let transcript = Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .scroll((state.scroll, 0))
                .block(Block::default().borders(Borders::ALL).title("Transcript"));
            f.render_widget(transcript, chunks[1]);

            let input_title = if state.busy {
                "Input (running... press Esc to cancel)"
            } else {
                "Input (Enter=send, Alt+Enter=newline, /help)"
            };
            let input = Paragraph::new(state.input.as_str())
                .wrap(Wrap { trim: false })
                .block(Block::default().borders(Borders::ALL).title(input_title));
            f.render_widget(input, chunks[2]);
        })?;

        tokio::select! {
            _ = tick.tick() => {}
            Some(ev) = ui_rx.recv() => {
                state.apply_ui_event(ev);
                while let Ok(more) = ui_rx.try_recv() {
                    state.apply_ui_event(more);
                }
            }
            Some(Ok(term_ev)) = term_events.next() => {
                if let TermEvent::Key(key) = term_ev {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    match (key.code, key.modifiers) {
                        (KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => {
                            agent.cancel();
                            break;
                        }
                        (KeyCode::Char('d'), m) if m.contains(KeyModifiers::CONTROL) => {
                            if state.input.is_empty() {
                                agent.cancel();
                                break;
                            }
                        }
                        (KeyCode::Esc, _) => {
                            if state.busy {
                                agent.cancel();
                                state.status = "CANCELLING".into();
                            }
                        }
                        (KeyCode::PageUp, _) => {
                            state.follow_bottom = false;
                            state.scroll = state.scroll.saturating_sub(10);
                        }
                        (KeyCode::PageDown, _) => {
                            state.scroll = state.scroll.saturating_add(10);
                        }
                        (KeyCode::Enter, m) if m.contains(KeyModifiers::ALT) || m.contains(KeyModifiers::SHIFT) => {
                            state.input.push('\n');
                        }
                        (KeyCode::Enter, _) => {
                            let prompt = state.input.trim().to_owned();
                            if prompt.is_empty() {
                                continue;
                            }
                            state.input.clear();
                            state.follow_bottom = true;

                            if prompt.starts_with('/') {
                                match handle_slash_command(&prompt, ctx, &mut state) {
                                    SlashAction::Quit => {
                                        agent.cancel();
                                        break;
                                    }
                                    SlashAction::Clear => {
                                        agent.clear().await;
                                        state.items.clear();
                                        state.items.push(TranscriptItem::System("Conversation cleared.".into()));
                                        continue;
                                    }
                                    SlashAction::Handled => continue,
                                    SlashAction::NotSlash => {}
                                }
                            }

                            if state.busy {
                                state.items.push(TranscriptItem::System("Agent is busy; press Esc to cancel first.".into()));
                                continue;
                            }

                            state.items.push(TranscriptItem::User(prompt.clone()));
                            state.busy = true;
                            state.status = "THINKING".into();
                            let agent_clone = Arc::clone(&agent);
                            tokio::spawn(async move {
                                let _ = agent_clone.followup(prompt).await;
                            });
                        }
                        (KeyCode::Backspace, _) => {
                            state.input.pop();
                        }
                        (KeyCode::Char(c), _) => {
                            state.input.push(c);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(())
}
