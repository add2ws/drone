//! Color palette and formatting helpers inspired by Claude Code & OMP.

use std::path::Path;

use ratatui::style::{Color, Modifier, Style};

/// Warm terracotta accent (Claude Code inspired).
pub const ACCENT: Color = Color::Rgb(217, 119, 87);
/// Soft sky blue for model / paths / command names (OMP inspired).
pub const ACCENT_SOFT: Color = Color::Rgb(116, 178, 224);
/// Soft emerald green for ready / tool ok.
pub const SUCCESS: Color = Color::Rgb(115, 201, 145);
/// Soft amber for running / tool call / warnings.
pub const WARN: Color = Color::Rgb(230, 192, 123);
/// Soft coral red for errors.
pub const ERROR: Color = Color::Rgb(224, 108, 117);
/// Primary foreground text.
pub const TEXT: Color = Color::Rgb(230, 232, 238);
/// Secondary / muted text.
pub const MUTED: Color = Color::Rgb(142, 150, 166);
/// Dim borders, dividers, thinking text.
pub const DIM: Color = Color::Rgb(88, 95, 110);
/// Subtle elevated surface for popups / code blocks.
pub const SURFACE: Color = Color::Rgb(30, 34, 42);
/// Highlighted row background in popups.
pub const SELECT_BG: Color = Color::Rgb(48, 56, 72);
/// Inline code foreground.
pub const CODE_FG: Color = Color::Rgb(152, 195, 121);

pub const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn spinner_frame(tick: usize) -> &'static str {
    SPINNER_FRAMES[tick % SPINNER_FRAMES.len()]
}

pub fn accent_bold() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub fn soft_bold() -> Style {
    Style::default().fg(ACCENT_SOFT).add_modifier(Modifier::BOLD)
}

pub fn muted() -> Style {
    Style::default().fg(MUTED)
}

pub fn dim() -> Style {
    Style::default().fg(DIM)
}

pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn shorten_path(path: &Path, max_chars: usize) -> String {
    let raw = path.display().to_string();
    let count = raw.chars().count();
    if count <= max_chars || max_chars <= 4 {
        return raw;
    }
    let tail: String = raw
        .chars()
        .skip(count.saturating_sub(max_chars - 1))
        .collect();
    format!("…{tail}")
}
