//! drone-tui: Ratatui interactive terminal UI plugin for drone.

mod commands;
mod input;
mod markdown;
mod theme;

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossterm::event::{self, Event as TermEvent, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use drone_core::{
    Agent, AgentErrorEvent, AgentReasoningDelta, AgentStepStart, AgentTextDelta, AgentToolCall,
    AgentToolResult, AgentTurnEnd, AgentTurnStart, NoticeLevel, PluginNotice, ToolRegistry, Usage,
};
use drone_mcp::{McpServerState, McpService};
use drone_rules::RulesService;
use drone_skills::SkillsService;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, Padding, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Wrap,
};
use rutis::{Ctx, Plugin};
use tokio::sync::mpsc;

use crate::commands::CommandPalette;
use crate::input::InputBuffer;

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

#[derive(Debug, Default, Clone, Copy)]
struct PluginCounts {
    tools: usize,
    rules: usize,
    skills: usize,
    mcp_connected: usize,
    mcp_total: usize,
}

impl PluginCounts {
    fn from_ctx(ctx: &Ctx) -> Self {
        let tools = ctx.get::<ToolRegistry>().map(|r| r.len()).unwrap_or(0);
        let rules = ctx.get::<RulesService>().map(|s| s.list().len()).unwrap_or(0);
        let skills = ctx
            .get::<SkillsService>()
            .map(|s| s.list().len())
            .unwrap_or(0);
        let (mcp_connected, mcp_total) = ctx
            .get::<McpService>()
            .map(|s| {
                let list = s.list();
                let connected = list
                    .iter()
                    .filter(|item| matches!(item.state, McpServerState::Connected { .. }))
                    .count();
                (connected, list.len())
            })
            .unwrap_or((0, 0));
        Self {
            tools,
            rules,
            skills,
            mcp_connected,
            mcp_total,
        }
    }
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
    plugins: PluginCounts,
    items: Vec<TranscriptItem>,
    input: InputBuffer,
    palette: CommandPalette,
    scroll: u16,
    follow_bottom: bool,
    busy: bool,
    status: String,
    turn_started_at: Option<Instant>,
    tick_count: usize,
    total_usage: Usage,
}

impl AppState {
    fn new(meta: TuiMeta) -> Self {
        Self {
            meta,
            plugins: PluginCounts::default(),
            items: Vec::new(),
            input: InputBuffer::new(),
            palette: CommandPalette::new(),
            scroll: 0,
            follow_bottom: true,
            busy: false,
            status: "ready".into(),
            turn_started_at: None,
            tick_count: 0,
            total_usage: Usage::default(),
        }
    }

    fn refresh_plugins(&mut self, ctx: &Ctx) {
        self.plugins = PluginCounts::from_ctx(ctx);
    }

    fn sync_palette(&mut self) {
        self.palette.sync_with_input(self.input.as_str());
    }

    fn apply_ui_event(&mut self, ev: UiEvent) {
        match ev {
            UiEvent::TurnStart(_) => {
                self.busy = true;
                self.status = "thinking".into();
                if self.turn_started_at.is_none() {
                    self.turn_started_at = Some(Instant::now());
                }
            }
            UiEvent::StepStart(step) => {
                self.status = format!("step {step}");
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
                self.status = format!("tool:{name}");
                self.items.push(TranscriptItem::ToolCall { name, input });
            }
            UiEvent::ToolResult { name, ok, content } => {
                self.status = "thinking".into();
                self.items.push(TranscriptItem::ToolResult { name, ok, content });
            }
            UiEvent::TurnEnd { usage } => {
                self.total_usage += usage;
                self.busy = false;
                self.status = "ready".into();
                self.turn_started_at = None;
            }
            UiEvent::Error(msg) => {
                self.items.push(TranscriptItem::Error(msg));
                self.busy = false;
                self.status = "ready".into();
                self.turn_started_at = None;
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
                    let normalized = text.replace("\r\n", "\n");
                    for (idx, l) in normalized.lines().enumerate() {
                        if idx == 0 {
                            lines.push(Line::from(vec![
                                Span::styled("❯ ", theme::accent_bold()),
                                Span::styled(
                                    l.to_owned(),
                                    Style::default()
                                        .fg(theme::TEXT)
                                        .add_modifier(Modifier::BOLD),
                                ),
                            ]));
                        } else {
                            lines.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled(
                                    l.to_owned(),
                                    Style::default()
                                        .fg(theme::TEXT)
                                        .add_modifier(Modifier::BOLD),
                                ),
                            ]));
                        }
                    }
                    lines.push(Line::raw(""));
                }
                TranscriptItem::Reasoning(text) => {
                    lines.push(Line::from(vec![
                        Span::styled("│ ", theme::dim()),
                        Span::styled(
                            "✦ thinking",
                            Style::default()
                                .fg(theme::DIM)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                    for l in text.replace("\r\n", "\n").lines() {
                        lines.push(Line::from(vec![
                            Span::styled("│ ", theme::dim()),
                            Span::styled(
                                l.to_owned(),
                                Style::default()
                                    .fg(theme::MUTED)
                                    .add_modifier(Modifier::ITALIC),
                            ),
                        ]));
                    }
                    lines.push(Line::raw(""));
                }
                TranscriptItem::Assistant(text) => {
                    lines.extend(markdown::render_assistant_markdown(text));
                    lines.push(Line::raw(""));
                }
                TranscriptItem::ToolCall { name, input } => {
                    let preview = markdown::format_tool_input_preview(input, 100);
                    let mut spans = vec![
                        Span::styled("⏺ ", Style::default().fg(theme::WARN)),
                        Span::styled(
                            name.clone(),
                            Style::default()
                                .fg(theme::WARN)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ];
                    if !preview.is_empty() {
                        spans.push(Span::styled("  ", theme::dim()));
                        spans.push(Span::styled(preview, theme::muted()));
                    }
                    lines.push(Line::from(spans));
                }
                TranscriptItem::ToolResult { name, ok, content } => {
                    let (icon, color) = if *ok {
                        ("✓", theme::SUCCESS)
                    } else {
                        ("✗", theme::ERROR)
                    };
                    if *ok {
                        let preview = markdown::truncate_single_line(content, 140);
                        lines.push(Line::from(vec![
                            Span::styled("  └─ ", theme::dim()),
                            Span::styled(format!("{icon} {name}"), Style::default().fg(color)),
                            Span::styled("  ", theme::dim()),
                            Span::styled(preview, theme::muted()),
                        ]));
                    } else {
                        let normalized = content.replace("\r\n", "\n");
                        let mut iter = normalized.lines();
                        let first = iter.next().unwrap_or("(empty error)");
                        lines.push(Line::from(vec![
                            Span::styled("  └─ ", theme::dim()),
                            Span::styled(
                                format!("{icon} {name}: "),
                                Style::default().fg(color).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(first.to_owned(), Style::default().fg(color)),
                        ]));
                        for rest in iter.take(4) {
                            lines.push(Line::from(vec![
                                Span::styled("     ", theme::dim()),
                                Span::styled(rest.to_owned(), Style::default().fg(theme::MUTED)),
                            ]));
                        }
                    }
                    lines.push(Line::raw(""));
                }
                TranscriptItem::System(msg) => {
                    let normalized = msg.replace("\r\n", "\n");
                    for (idx, l) in normalized.lines().enumerate() {
                        if idx == 0 {
                            lines.push(Line::from(vec![
                                Span::styled("ℹ ", Style::default().fg(theme::ACCENT_SOFT)),
                                Span::styled(
                                    l.to_owned(),
                                    Style::default()
                                        .fg(theme::ACCENT_SOFT)
                                        .add_modifier(Modifier::BOLD),
                                ),
                            ]));
                        } else {
                            lines.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled(l.to_owned(), Style::default().fg(theme::TEXT)),
                            ]));
                        }
                    }
                    lines.push(Line::raw(""));
                }
                TranscriptItem::Error(msg) => {
                    let normalized = msg.replace("\r\n", "\n");
                    let mut iter = normalized.lines();
                    if let Some(first) = iter.next() {
                        lines.push(Line::from(vec![
                            Span::styled("┃ ", Style::default().fg(theme::ERROR)),
                            Span::styled(
                                format!("✗ {first}"),
                                Style::default()
                                    .fg(theme::ERROR)
                                    .add_modifier(Modifier::BOLD),
                            ),
                        ]));
                        for rest in iter {
                            lines.push(Line::from(vec![
                                Span::styled("┃ ", Style::default().fg(theme::ERROR)),
                                Span::styled(rest.to_owned(), Style::default().fg(theme::ERROR)),
                            ]));
                        }
                    } else {
                        lines.push(Line::from(vec![
                            Span::styled("┃ ", Style::default().fg(theme::ERROR)),
                            Span::styled(
                                "✗ (unknown error)".to_owned(),
                                Style::default()
                                    .fg(theme::ERROR)
                                    .add_modifier(Modifier::BOLD),
                            ),
                        ]));
                    }
                    lines.push(Line::raw(""));
                }
            }
        }
        lines
    }
}

fn handle_slash_command(cmd: &str, ctx: &Ctx, state: &mut AppState) -> SlashAction {
    match cmd.trim() {
        "/quit" | "/exit" => SlashAction::Quit,
        "/clear" => SlashAction::Clear,
        "/help" => {
            state.items.push(TranscriptItem::System(
                "Commands & Shortcuts\n  /tools   - list registered tools (builtin / skill / mcp)\n  /rules   - reload and list auto-injected rule files\n  /skills  - reload and list discovered skills\n  /mcp     - show MCP server statuses\n  /clear   - reset conversation history\n  /quit    - exit drone\n\n  Shortcuts: Enter send · Alt+Enter newline · / command palette · ↑↓ history\n             PgUp/PgDn scroll · Esc cancel turn · Ctrl+C quit"
                    .into(),
            ));
            SlashAction::Handled
        }
        "/tools" => {
            if let Some(reg) = ctx.get::<ToolRegistry>() {
                let mut lines = vec![format!("Registered tools ({}):", reg.len())];
                for info in reg.list_info() {
                    lines.push(format!("  • {}  [{}]", info.name, info.source));
                }
                state.items.push(TranscriptItem::System(lines.join("\n")));
            } else {
                state
                    .items
                    .push(TranscriptItem::System("ToolRegistry not mounted.".into()));
            }
            state.refresh_plugins(ctx);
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
                            "  • {} ({} bytes{})",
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
            state.refresh_plugins(ctx);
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
                        lines.push(format!("  • {} — {}", s.name, s.description));
                    }
                    state.items.push(TranscriptItem::System(lines.join("\n")));
                }
            } else {
                state
                    .items
                    .push(TranscriptItem::System("SkillsPlugin is not mounted.".into()));
            }
            state.refresh_plugins(ctx);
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
                        lines.push(format!("  • {}: {st}", s.name));
                    }
                    state.items.push(TranscriptItem::System(lines.join("\n")));
                }
            } else {
                state
                    .items
                    .push(TranscriptItem::System("McpPlugin is not mounted.".into()));
            }
            state.refresh_plugins(ctx);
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

struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(e) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(e);
        }
        Ok(Self { active: true })
    }

    fn leave(&mut self) {
        if self.active {
            self.active = false;
            let _ = disable_raw_mode();
            let mut stdout = io::stdout();
            let _ = execute!(stdout, LeaveAlternateScreen);
        }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        self.leave();
    }
}

fn spawn_terminal_reader(
    stop: Arc<AtomicBool>,
) -> io::Result<(
    mpsc::UnboundedReceiver<TermEvent>,
    std::thread::JoinHandle<()>,
)> {
    let (tx, rx) = mpsc::unbounded_channel();
    let handle = std::thread::Builder::new()
        .name("drone-tty-input".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match event::poll(Duration::from_millis(50)) {
                    Ok(true) => match event::read() {
                        Ok(ev) => {
                            if tx.send(ev).is_err() {
                                break;
                            }
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    },
                    Ok(false) => {}
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            }
        })?;
    Ok((rx, handle))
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

    let mut guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;

    let stop_reader = Arc::new(AtomicBool::new(false));
    let (mut term_rx, reader_handle) = spawn_terminal_reader(Arc::clone(&stop_reader))?;

    let res = run_loop(&mut terminal, ctx, agent, &mut ui_rx, &mut term_rx, meta).await;

    stop_reader.store(true, Ordering::Relaxed);
    drop(term_rx);
    let _ = reader_handle.join();
    let _ = terminal.show_cursor();
    guard.leave();
    res
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    ctx: &Ctx,
    agent: Arc<dyn Agent>,
    ui_rx: &mut mpsc::UnboundedReceiver<UiEvent>,
    term_rx: &mut mpsc::UnboundedReceiver<TermEvent>,
    meta: TuiMeta,
) -> io::Result<()> {
    let mut state = AppState::new(meta);
    state.refresh_plugins(ctx);

    let mut tick = tokio::time::interval(Duration::from_millis(100));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        let mut last_max_scroll: u16 = 0;
        terminal.draw(|f| {
            last_max_scroll = render_ui(f, &mut state);
        })?;

        let mut should_quit = false;
        tokio::select! {
            _ = tick.tick() => {
                state.tick_count = state.tick_count.wrapping_add(1);
            }
            Some(ev) = ui_rx.recv() => {
                let mut need_refresh = matches!(ev, UiEvent::Notice { .. });
                state.apply_ui_event(ev);
                while let Ok(more) = ui_rx.try_recv() {
                    if matches!(more, UiEvent::Notice { .. }) {
                        need_refresh = true;
                    }
                    state.apply_ui_event(more);
                }
                if need_refresh {
                    state.refresh_plugins(ctx);
                }
            }
            maybe_ev = term_rx.recv() => {
                let Some(first_ev) = maybe_ev else {
                    break;
                };
                let mut batch = vec![first_ev];
                while let Ok(more) = term_rx.try_recv() {
                    batch.push(more);
                }
                for term_ev in batch {
                    if handle_term_event(term_ev, ctx, &agent, &mut state, last_max_scroll).await {
                        should_quit = true;
                        break;
                    }
                }
            }
        }
        if should_quit {
            break;
        }
    }

    Ok(())
}

fn render_ui(f: &mut ratatui::Frame<'_>, state: &mut AppState) -> u16 {
    let area = f.area();
    let input_visible_lines = state.input.line_count().clamp(1, 5) as u16;
    let input_height = input_visible_lines + 2;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),            // Clean top bar + divider
            Constraint::Min(4),               // Transcript / Welcome card
            Constraint::Length(input_height), // Rounded composer box
            Constraint::Length(1),            // Compact keybind & usage footer
        ])
        .split(area);

    render_header(f, chunks[0], state);
    let max_scroll = render_transcript(f, chunks[1], state);
    render_input(f, chunks[2], state);
    render_footer(f, chunks[3], state);

    if state.palette.is_open() {
        render_command_palette(f, chunks[1], chunks[2], &state.palette);
    }

    max_scroll
}

fn render_header(f: &mut ratatui::Frame<'_>, area: Rect, state: &AppState) {
    let max_cwd = (area.width as usize).saturating_sub(48).max(16);
    let cwd_display = theme::shorten_path(&state.meta.cwd, max_cwd);

    let left_spans = vec![
        Span::styled(" ◆ drone ", theme::accent_bold()),
        Span::styled(format!("v{}", env!("CARGO_PKG_VERSION")), theme::dim()),
        Span::styled("  ·  ", theme::dim()),
        Span::styled(
            format!("{}:{}", state.meta.provider, state.meta.model),
            theme::soft_bold(),
        ),
        Span::styled("  ·  ", theme::dim()),
        Span::styled(cwd_display, theme::muted()),
    ];

    let right_spans = if state.busy {
        let spin = theme::spinner_frame(state.tick_count);
        let elapsed = state
            .turn_started_at
            .map(|t| format!(" {:.1}s", t.elapsed().as_secs_f32()))
            .unwrap_or_default();
        vec![
            Span::styled(
                format!("{spin} {}{elapsed} ", state.status),
                Style::default()
                    .fg(theme::WARN)
                    .add_modifier(Modifier::BOLD),
            ),
        ]
    } else {
        vec![
            Span::styled("● ", Style::default().fg(theme::SUCCESS)),
            Span::styled("ready ", theme::muted()),
        ]
    };

    let left_width: usize = left_spans.iter().map(|s| s.width()).sum();
    let right_width: usize = right_spans.iter().map(|s| s.width()).sum();
    let gap = (area.width as usize).saturating_sub(left_width + right_width);

    let mut line_spans = left_spans;
    line_spans.push(Span::raw(" ".repeat(gap)));
    line_spans.extend(right_spans);

    let header = Paragraph::new(Line::from(line_spans)).block(
        Block::default()
            .borders(Borders::BOTTOM)
            .border_style(theme::dim()),
    );
    f.render_widget(header, area);
}

fn render_transcript(f: &mut ratatui::Frame<'_>, area: Rect, state: &mut AppState) -> u16 {
    if state.items.is_empty() {
        render_welcome_card(f, area, state);
        state.scroll = 0;
        return 0;
    }

    let content_area = Rect {
        x: area.x + 1,
        y: area.y,
        width: area.width.saturating_sub(2).max(1),
        height: area.height,
    };

    let lines = state.render_lines();
    let view_height = content_area.height as usize;
    let inner_width = content_area.width as usize;
    let visual_lines = estimate_wrapped_lines(&lines, inner_width);
    let max_scroll = visual_lines
        .saturating_sub(view_height)
        .min(u16::MAX as usize) as u16;

    if state.follow_bottom {
        state.scroll = max_scroll;
    } else {
        state.scroll = state.scroll.min(max_scroll);
    }

    let transcript = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((state.scroll, 0));
    f.render_widget(transcript, content_area);

    if max_scroll > 0 {
        let mut scrollbar_state =
            ScrollbarState::new(max_scroll as usize).position(state.scroll as usize);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some("│"))
            .thumb_symbol("┃")
            .track_style(theme::dim())
            .thumb_style(Style::default().fg(theme::ACCENT));
        f.render_stateful_widget(scrollbar, area, &mut scrollbar_state);
    }

    max_scroll
}

fn render_welcome_card(f: &mut ratatui::Frame<'_>, area: Rect, state: &AppState) {
    let card_width = area.width.saturating_sub(4).clamp(32, 74);
    let card_height = 9u16.min(area.height.saturating_sub(1)).max(5);
    let x = area.x + 2;
    let y = area.y + 1;
    let card_area = Rect {
        x,
        y,
        width: card_width.min(area.width.saturating_sub(2)),
        height: card_height,
    };

    let mcp_summary = if state.plugins.mcp_total == 0 {
        "0 mcp".to_owned()
    } else {
        format!("{}/{} mcp", state.plugins.mcp_connected, state.plugins.mcp_total)
    };

    let body = vec![
        Line::from(vec![
            Span::styled("◆ ", theme::accent_bold()),
            Span::styled(
                "Welcome to drone",
                Style::default()
                    .fg(theme::TEXT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  powered by rutis", theme::muted()),
        ]),
        Line::raw(""),
        Line::from(vec![
            Span::styled("  model    ", theme::dim()),
            Span::styled(
                format!("{}:{}", state.meta.provider, state.meta.model),
                Style::default().fg(theme::ACCENT_SOFT),
            ),
        ]),
        Line::from(vec![
            Span::styled("  cwd      ", theme::dim()),
            Span::styled(
                theme::shorten_path(&state.meta.cwd, card_width.saturating_sub(15) as usize),
                Style::default().fg(theme::TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled("  plugins  ", theme::dim()),
            Span::styled(
                format!(
                    "{} tools · {} rules · {} skills · {}",
                    state.plugins.tools,
                    state.plugins.rules,
                    state.plugins.skills,
                    mcp_summary
                ),
                Style::default().fg(theme::SUCCESS),
            ),
        ]),
        Line::raw(""),
        Line::from(vec![
            Span::styled("  Type a prompt to begin, or press ", theme::muted()),
            Span::styled("/", theme::accent_bold()),
            Span::styled(" to open the command palette.", theme::muted()),
        ]),
    ];

    let card = Paragraph::new(body)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme::ACCENT))
                .padding(Padding::horizontal(1))
                .style(Style::default().bg(theme::SURFACE)),
        );
    f.render_widget(card, card_area);
}

fn render_input(f: &mut ratatui::Frame<'_>, area: Rect, state: &AppState) {
    let border_color = if state.busy {
        theme::WARN
    } else if state.palette.is_open() || !state.input.is_empty() {
        theme::ACCENT
    } else {
        theme::DIM
    };

    let title_right = if state.busy {
        " running · Esc to cancel "
    } else if !state.follow_bottom {
        " scrolled · PgDn to bottom "
    } else {
        ""
    };

    let mut block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_color))
        .padding(Padding::horizontal(1));
    if !title_right.is_empty() {
        block = block.title_top(
            Line::from(Span::styled(title_right, Style::default().fg(theme::WARN))).right_aligned(),
        );
    }

    let inner = block.inner(area);
    f.render_widget(block, area);

    let (cursor_row, cursor_col) = state.input.cursor_visual_pos();
    let visible_rows = inner.height.max(1) as usize;
    let scroll_y = cursor_row.saturating_sub(visible_rows.saturating_sub(1)) as u16;

    let input_lines: Vec<Line<'static>> = if state.input.is_empty() {
        vec![Line::from(vec![
            Span::styled("❯ ", theme::accent_bold()),
            Span::styled("Ask anything, or type / for commands…", theme::dim()),
        ])]
    } else {
        state
            .input
            .as_str()
            .split('\n')
            .enumerate()
            .map(|(idx, line)| {
                let prefix = if idx == 0 {
                    Span::styled("❯ ", theme::accent_bold())
                } else {
                    Span::styled("· ", theme::dim())
                };
                Line::from(vec![
                    prefix,
                    Span::styled(line.to_owned(), Style::default().fg(theme::TEXT)),
                ])
            })
            .collect()
    };

    let paragraph = Paragraph::new(input_lines).scroll((scroll_y, 0));
    f.render_widget(paragraph, inner);

    if inner.width > 2 && inner.height > 0 {
        let prompt_cols = 2usize; // "❯ " / "· "
        let rel_row = cursor_row.saturating_sub(scroll_y as usize);
        let max_col = inner.width.saturating_sub(1) as usize;
        let cx = inner.x + (prompt_cols + cursor_col).min(max_col) as u16;
        let cy = inner.y + (rel_row.min(visible_rows.saturating_sub(1))) as u16;
        f.set_cursor_position(Position::new(cx, cy));
    }
}

fn render_command_palette(
    f: &mut ratatui::Frame<'_>,
    transcript_area: Rect,
    input_area: Rect,
    palette: &CommandPalette,
) {
    let items = palette.items();
    let max_visible = transcript_area.height.saturating_sub(1).min(9).max(3) as usize;
    let row_count = items.len().max(1).min(max_visible);
    let popup_height = (row_count as u16) + 2;
    let popup_width = input_area.width.saturating_sub(2).clamp(36, 70);

    let popup_y = input_area.y.saturating_sub(popup_height);
    let popup_x = input_area.x + 1;
    let popup_area = Rect {
        x: popup_x,
        y: popup_y,
        width: popup_width.min(input_area.width),
        height: popup_height.min(input_area.y),
    };
    if popup_area.height < 3 || popup_area.width < 12 {
        return;
    }

    f.render_widget(Clear, popup_area);

    let counter = format!(" {}/{} ", items.len(), commands::SLASH_COMMANDS.len());
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::ACCENT))
        .style(Style::default().bg(theme::SURFACE))
        .title(Line::from(Span::styled(" Commands ", theme::accent_bold())))
        .title_top(Line::from(Span::styled(counter, theme::muted())).right_aligned());

    let inner = block.inner(popup_area);
    f.render_widget(block, popup_area);

    let mut lines = Vec::new();
    if items.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("  No matching commands", theme::muted()),
        ]));
    } else {
        let selected = palette.selected_index();
        let window_start = if selected >= max_visible {
            selected + 1 - max_visible
        } else {
            0
        };
        let visible_width = inner.width as usize;

        for (offset, cmd) in items.iter().skip(window_start).take(max_visible).enumerate() {
            let idx = window_start + offset;
            let is_selected = idx == selected;
            let row_bg = if is_selected {
                theme::SELECT_BG
            } else {
                theme::SURFACE
            };
            let marker = if is_selected { " ▸ " } else { "   " };
            let name_padded = format!("{:<9}", cmd.name);
            let used = 3 + name_padded.len() + 1;
            let desc_budget = visible_width.saturating_sub(used + 1);
            let desc = markdown::truncate_single_line(cmd.description, desc_budget.max(8));
            let fill = visible_width.saturating_sub(used + desc.chars().count());

            lines.push(Line::from(vec![
                Span::styled(
                    marker,
                    Style::default()
                        .fg(theme::ACCENT)
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    name_padded,
                    Style::default()
                        .fg(if is_selected {
                            theme::TEXT
                        } else {
                            theme::ACCENT_SOFT
                        })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(" ", Style::default().bg(row_bg)),
                Span::styled(
                    desc,
                    Style::default()
                        .fg(if is_selected {
                            theme::TEXT
                        } else {
                            theme::MUTED
                        })
                        .bg(row_bg),
                ),
                Span::styled(" ".repeat(fill), Style::default().bg(row_bg)),
            ]));
        }
    }

    let list = Paragraph::new(lines).style(Style::default().bg(theme::SURFACE));
    f.render_widget(list, inner);
}

fn render_footer(f: &mut ratatui::Frame<'_>, area: Rect, state: &AppState) {
    let hints = if state.palette.is_open() {
        vec![
            Span::styled(" ↑↓ ", theme::soft_bold()),
            Span::styled("select  ", theme::muted()),
            Span::styled("Tab ", theme::soft_bold()),
            Span::styled("complete  ", theme::muted()),
            Span::styled("Enter ", theme::soft_bold()),
            Span::styled("run  ", theme::muted()),
            Span::styled("Esc ", theme::soft_bold()),
            Span::styled("close", theme::muted()),
        ]
    } else if state.busy {
        vec![
            Span::styled(" Esc ", Style::default().fg(theme::WARN).add_modifier(Modifier::BOLD)),
            Span::styled("cancel  ", theme::muted()),
            Span::styled("PgUp/PgDn ", theme::soft_bold()),
            Span::styled("scroll  ", theme::muted()),
            Span::styled("Ctrl+C ", theme::soft_bold()),
            Span::styled("quit", theme::muted()),
        ]
    } else {
        vec![
            Span::styled(" Enter ", theme::soft_bold()),
            Span::styled("send  ", theme::muted()),
            Span::styled("Alt+Enter ", theme::soft_bold()),
            Span::styled("newline  ", theme::muted()),
            Span::styled("/ ", theme::accent_bold()),
            Span::styled("commands  ", theme::muted()),
            Span::styled("PgUp/PgDn ", theme::soft_bold()),
            Span::styled("scroll  ", theme::muted()),
            Span::styled("Ctrl+C ", theme::soft_bold()),
            Span::styled("quit", theme::muted()),
        ]
    };

    let usage_text = format!(
        "↑{} ↓{} · {} tools ",
        theme::format_tokens(state.total_usage.input_tokens),
        theme::format_tokens(state.total_usage.output_tokens),
        state.plugins.tools,
    );
    let right_span = Span::styled(usage_text, theme::dim());

    let left_w: usize = hints.iter().map(|s| s.width()).sum();
    let right_w = right_span.width();
    let gap = (area.width as usize).saturating_sub(left_w + right_w);

    let mut spans = hints;
    spans.push(Span::raw(" ".repeat(gap)));
    spans.push(right_span);

    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

async fn handle_term_event(
    term_ev: TermEvent,
    ctx: &Ctx,
    agent: &Arc<dyn Agent>,
    state: &mut AppState,
    max_scroll: u16,
) -> bool {
    let TermEvent::Key(key) = term_ev else {
        return false;
    };
    if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
        return false;
    }

    // Global quit shortcuts.
    match (key.code, key.modifiers) {
        (KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => {
            agent.cancel();
            return true;
        }
        (KeyCode::Char('d'), m) if m.contains(KeyModifiers::CONTROL) => {
            if state.input.is_empty() {
                agent.cancel();
                return true;
            }
        }
        _ => {}
    }

    // Intercept navigation keys when the slash command palette is open.
    if state.palette.is_open() {
        match (key.code, key.modifiers) {
            (KeyCode::Up, _) => {
                state.palette.move_up();
                return false;
            }
            (KeyCode::Down, _) => {
                state.palette.move_down();
                return false;
            }
            (KeyCode::Char('p'), m) if m.contains(KeyModifiers::CONTROL) => {
                state.palette.move_up();
                return false;
            }
            (KeyCode::Char('n'), m) if m.contains(KeyModifiers::CONTROL) => {
                state.palette.move_down();
                return false;
            }
            (KeyCode::Tab, _) => {
                if let Some(cmd) = state.palette.selected_command() {
                    state.input.set_text(cmd.name);
                    state.sync_palette();
                }
                return false;
            }
            (KeyCode::Esc, _) => {
                state.palette.dismiss();
                return false;
            }
            (KeyCode::Enter, m)
                if !m.contains(KeyModifiers::ALT) && !m.contains(KeyModifiers::SHIFT) =>
            {
                if let Some(cmd) = state.palette.selected_command() {
                    let chosen = cmd.name.to_owned();
                    state.input.clear();
                    state.sync_palette();
                    return submit_prompt(chosen, ctx, agent, state).await;
                }
            }
            _ => {}
        }
    }

    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if state.busy {
                agent.cancel();
                state.status = "cancelling".into();
            }
        }
        (KeyCode::PageUp, _) => {
            state.follow_bottom = false;
            state.scroll = state.scroll.saturating_sub(10);
        }
        (KeyCode::PageDown, _) => {
            state.scroll = state.scroll.saturating_add(10).min(max_scroll);
            if state.scroll >= max_scroll {
                state.follow_bottom = true;
            }
        }
        (KeyCode::Up, m) if m.contains(KeyModifiers::CONTROL) => {
            state.follow_bottom = false;
            state.scroll = state.scroll.saturating_sub(3);
        }
        (KeyCode::Down, m) if m.contains(KeyModifiers::CONTROL) => {
            state.scroll = state.scroll.saturating_add(3).min(max_scroll);
            if state.scroll >= max_scroll {
                state.follow_bottom = true;
            }
        }
        (KeyCode::Up, _) if !state.input.is_multiline() => {
            state.input.history_prev();
            state.sync_palette();
        }
        (KeyCode::Down, _) if !state.input.is_multiline() => {
            state.input.history_next();
            state.sync_palette();
        }
        (KeyCode::Left, _) => state.input.move_left(),
        (KeyCode::Right, _) => state.input.move_right(),
        (KeyCode::Home, _) => state.input.move_home(),
        (KeyCode::End, _) => state.input.move_end(),
        (KeyCode::Char('a'), m) if m.contains(KeyModifiers::CONTROL) => state.input.move_home(),
        (KeyCode::Char('e'), m) if m.contains(KeyModifiers::CONTROL) => state.input.move_end(),
        (KeyCode::Char('u'), m) if m.contains(KeyModifiers::CONTROL) => {
            state.input.delete_to_start();
            state.sync_palette();
        }
        (KeyCode::Char('k'), m) if m.contains(KeyModifiers::CONTROL) => {
            state.input.delete_to_end();
            state.sync_palette();
        }
        (KeyCode::Char('w'), m) if m.contains(KeyModifiers::CONTROL) => {
            state.input.delete_prev_word();
            state.sync_palette();
        }
        (KeyCode::Enter, m)
            if m.contains(KeyModifiers::ALT) || m.contains(KeyModifiers::SHIFT) =>
        {
            state.input.insert_newline();
            state.sync_palette();
        }
        (KeyCode::Enter, _) => {
            let prompt = state.input.as_str().trim().to_owned();
            if prompt.is_empty() {
                return false;
            }
            state.input.clear();
            state.sync_palette();
            return submit_prompt(prompt, ctx, agent, state).await;
        }
        (KeyCode::Backspace, _) => {
            state.input.backspace();
            state.sync_palette();
        }
        (KeyCode::Delete, _) => {
            state.input.delete();
            state.sync_palette();
        }
        (KeyCode::Char(c), m) if !m.contains(KeyModifiers::CONTROL) => {
            state.input.insert_char(c);
            state.sync_palette();
        }
        _ => {}
    }

    false
}

async fn submit_prompt(
    prompt: String,
    ctx: &Ctx,
    agent: &Arc<dyn Agent>,
    state: &mut AppState,
) -> bool {
    state.follow_bottom = true;
    state.input.push_history(prompt.clone());

    if prompt.starts_with('/') {
        match handle_slash_command(&prompt, ctx, state) {
            SlashAction::Quit => {
                agent.cancel();
                return true;
            }
            SlashAction::Clear => {
                agent.clear().await;
                state.items.clear();
                state.scroll = 0;
                return false;
            }
            SlashAction::Handled => return false,
            SlashAction::NotSlash => {
                state.items.push(TranscriptItem::System(format!(
                    "Unknown command: {prompt} (type / to see available commands)"
                )));
                return false;
            }
        }
    }

    if state.busy {
        state.items.push(TranscriptItem::System(
            "Agent is busy; press Esc to cancel first.".into(),
        ));
        return false;
    }

    state.items.push(TranscriptItem::User(prompt.clone()));
    state.busy = true;
    state.status = "thinking".into();
    state.turn_started_at = Some(Instant::now());
    let agent_clone = Arc::clone(agent);
    tokio::spawn(async move {
        let _ = agent_clone.followup(prompt).await;
    });

    false
}

fn estimate_wrapped_lines(lines: &[Line<'_>], width: usize) -> usize {
    let w = width.max(1);
    lines
        .iter()
        .map(|line| line.width().max(1).div_ceil(w))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiline_error_renders_every_line_and_estimates_wrap() {
        let mut state = AppState::new(TuiMeta {
            cwd: PathBuf::from("."),
            model: "gpt-4o".into(),
            provider: "openai".into(),
        });
        state.apply_ui_event(UiEvent::Error(
            "llm api error (status 401): invalid_api_key: Incorrect API key provided\n  url: https://api.openai.com/v1/chat/completions\n  request-id: req_12345".into(),
        ));

        let lines = state.render_lines();
        let rendered: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect();

        assert!(
            rendered
                .iter()
                .any(|l| l.contains("Incorrect API key provided")),
            "expected error summary line in {rendered:?}"
        );
        assert!(
            rendered
                .iter()
                .any(|l| l.contains("url: https://api.openai.com")),
            "expected url detail line in {rendered:?}"
        );
        assert!(
            rendered.iter().any(|l| l.contains("request-id: req_12345")),
            "expected request-id detail line in {rendered:?}"
        );

        let wrapped = estimate_wrapped_lines(&lines, 30);
        assert!(wrapped > lines.len());
    }

    #[test]
    fn slash_command_palette_filters_navigates_and_dismisses() {
        let mut palette = CommandPalette::new();

        palette.sync_with_input("hello");
        assert!(!palette.is_open());

        palette.sync_with_input("/");
        assert!(palette.is_open());
        assert_eq!(palette.items().len(), commands::SLASH_COMMANDS.len());
        assert_eq!(palette.selected_command().unwrap().name, "/help");

        palette.move_down();
        assert_eq!(palette.selected_command().unwrap().name, "/tools");
        palette.move_up();
        assert_eq!(palette.selected_command().unwrap().name, "/help");
        palette.move_up();
        assert_eq!(palette.selected_command().unwrap().name, "/quit");

        palette.sync_with_input("/sk");
        assert!(palette.is_open());
        assert_eq!(palette.selected_command().unwrap().name, "/skills");

        palette.sync_with_input("/qu");
        assert!(palette.is_open());
        assert_eq!(palette.items().len(), 1);
        assert_eq!(palette.selected_command().unwrap().name, "/quit");

        palette.dismiss();
        assert!(!palette.is_open());

        // Further typing re-opens the palette.
        palette.sync_with_input("/q");
        assert!(palette.is_open());

        // Adding a space closes the palette.
        palette.sync_with_input("/quit ");
        assert!(!palette.is_open());
    }

    #[test]
    fn ratatui_test_backend_renders_welcome_and_command_palette() {
        use ratatui::backend::TestBackend;

        let backend = TestBackend::new(90, 28);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut state = AppState::new(TuiMeta {
            cwd: PathBuf::from("/workspace/demo"),
            model: "claude-sonnet-4".into(),
            provider: "anthropic".into(),
        });
        state.plugins = PluginCounts {
            tools: 5,
            rules: 2,
            skills: 1,
            mcp_connected: 1,
            mcp_total: 1,
        };

        // 1. Welcome state
        terminal
            .draw(|f| {
                render_ui(f, &mut state);
            })
            .unwrap();
        let buf = terminal.backend().buffer().clone();
        let screen: String = buf
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("Welcome to drone"));
        assert!(screen.contains("anthropic:claude-sonnet-4"));
        assert!(screen.contains("5 tools"));

        // 2. Open slash command palette
        state.input.set_text("/t");
        state.sync_palette();
        terminal
            .draw(|f| {
                render_ui(f, &mut state);
            })
            .unwrap();
        let buf = terminal.backend().buffer().clone();
        let screen: String = buf
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("Commands"));
        assert!(screen.contains("/tools"));
    }

    #[test]
    fn input_buffer_handles_utf8_cursor_and_history() {
        let mut buf = InputBuffer::new();
        for ch in "你好world".chars() {
            buf.insert_char(ch);
        }
        assert_eq!(buf.cursor_visual_pos(), (0, 9)); // 2*2 + 5

        buf.move_left();
        buf.move_left();
        buf.insert_char('!');
        assert_eq!(buf.as_str(), "你好wor!ld");

        buf.move_home();
        buf.delete();
        assert_eq!(buf.as_str(), "好wor!ld");

        buf.move_end();
        buf.delete_prev_word();
        assert_eq!(buf.as_str(), "");

        buf.push_history("first prompt".into());
        buf.push_history("second prompt".into());
        buf.insert_char('x');
        buf.history_prev();
        assert_eq!(buf.as_str(), "second prompt");
        buf.history_prev();
        assert_eq!(buf.as_str(), "first prompt");
        buf.history_next();
        assert_eq!(buf.as_str(), "second prompt");
        buf.history_next();
        assert_eq!(buf.as_str(), "x");
    }

    #[test]
    fn markdown_and_tool_preview_render_cleanly() {
        let md = "## Summary\n- item with `code` and **bold**\n```rust\nfn main() {}\n```";
        let lines = markdown::render_assistant_markdown(md);
        let text: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect();
        assert!(text.iter().any(|l| l.contains("Summary")));
        assert!(text.iter().any(|l| l.contains("code") && l.contains("bold")));
        assert!(text.iter().any(|l| l.contains("fn main() {}")));

        let preview = markdown::format_tool_input_preview(r#"{"command":"cargo test"}"#, 80);
        assert_eq!(preview, "cargo test");
    }
}
