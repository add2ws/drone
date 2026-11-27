//! Lightweight Markdown & tool-call formatting for the TUI transcript.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::theme;

/// Render an assistant response with lightweight Markdown highlighting
/// (fenced code blocks, headings, bullet lists, inline `code`, and **bold**).
pub fn render_assistant_markdown(text: &str) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut in_code = false;
    let mut first_line = true;

    for raw_line in text.replace("\r\n", "\n").lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            let lang = trimmed.trim_start_matches('`').trim();
            if !in_code {
                in_code = true;
                let label = if lang.is_empty() {
                    "code".to_owned()
                } else {
                    lang.to_owned()
                };
                out.push(Line::from(vec![
                    Span::styled("  ┌─ ", theme::dim()),
                    Span::styled(label, Style::default().fg(theme::ACCENT_SOFT)),
                ]));
            } else {
                in_code = false;
                out.push(Line::from(Span::styled("  └─", theme::dim())));
            }
            first_line = false;
            continue;
        }

        if in_code {
            out.push(Line::from(vec![
                Span::styled("  │ ", theme::dim()),
                Span::styled(raw_line.to_owned(), Style::default().fg(theme::CODE_FG)),
            ]));
            first_line = false;
            continue;
        }

        let prefix = if first_line {
            first_line = false;
            Span::styled("● ", Style::default().fg(theme::ACCENT_SOFT))
        } else {
            Span::raw("  ")
        };

        if let Some(rest) = strip_heading(trimmed) {
            out.push(Line::from(vec![
                prefix,
                Span::styled(
                    rest.to_owned(),
                    Style::default()
                        .fg(theme::TEXT)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            continue;
        }

        if let Some((indent, rest)) = strip_bullet(raw_line) {
            let mut spans = vec![
                prefix,
                Span::raw(indent.to_owned()),
                Span::styled("• ", Style::default().fg(theme::ACCENT)),
            ];
            spans.extend(parse_inline_spans(rest, Style::default().fg(theme::TEXT)));
            out.push(Line::from(spans));
            continue;
        }

        let mut spans = vec![prefix];
        spans.extend(parse_inline_spans(raw_line, Style::default().fg(theme::TEXT)));
        out.push(Line::from(spans));
    }

    if out.is_empty() {
        out.push(Line::from(Span::styled(
            "● ",
            Style::default().fg(theme::ACCENT_SOFT),
        )));
    }

    out
}

fn strip_heading(trimmed: &str) -> Option<&str> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if let Some(after_space) = rest.strip_prefix(' ') {
            return Some(after_space.trim());
        }
    }
    None
}

fn strip_bullet(line: &str) -> Option<(&str, &str)> {
    let indent_len = line.len() - line.trim_start_matches(' ').len();
    let indent = &line[..indent_len];
    let rest = &line[indent_len..];
    if let Some(item) = rest.strip_prefix("- ").or_else(|| rest.strip_prefix("* ")) {
        return Some((indent, item));
    }
    None
}

/// Parse inline `` `code` `` and `**bold**` segments into styled spans.
fn parse_inline_spans(line: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;

    while !rest.is_empty() {
        let next_code = rest.find('`');
        let next_bold = rest.find("**");

        match (next_code, next_bold) {
            (Some(c_idx), b_opt) if b_opt.is_none_or(|b_idx| c_idx < b_idx) => {
                if c_idx > 0 {
                    spans.push(Span::styled(rest[..c_idx].to_owned(), base));
                }
                let after = &rest[c_idx + 1..];
                if let Some(end) = after.find('`') {
                    let code = &after[..end];
                    spans.push(Span::styled(
                        format!(" {code} "),
                        Style::default().fg(theme::CODE_FG).bg(theme::SURFACE),
                    ));
                    rest = &after[end + 1..];
                } else {
                    spans.push(Span::styled(rest[c_idx..].to_owned(), base));
                    break;
                }
            }
            (_, Some(b_idx)) => {
                if b_idx > 0 {
                    spans.push(Span::styled(rest[..b_idx].to_owned(), base));
                }
                let after = &rest[b_idx + 2..];
                if let Some(end) = after.find("**") {
                    let bold = &after[..end];
                    spans.push(Span::styled(
                        bold.to_owned(),
                        base.add_modifier(Modifier::BOLD),
                    ));
                    rest = &after[end + 2..];
                } else {
                    spans.push(Span::styled(rest[b_idx..].to_owned(), base));
                    break;
                }
            }
            (None, None) => {
                spans.push(Span::styled(rest.to_owned(), base));
                break;
            }
            _ => {
                spans.push(Span::styled(rest.to_owned(), base));
                break;
            }
        }
    }

    spans
}

/// Format tool input JSON into a concise, human-readable preview (Claude Code / OMP style).
pub fn format_tool_input_preview(raw: &str, max_chars: usize) -> String {
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw) {
        let priority_keys = [
            "command",
            "path",
            "file_path",
            "name",
            "skill",
            "query",
            "url",
            "pattern",
        ];
        for key in priority_keys {
            if let Some(val) = map.get(key) {
                let rendered = match val {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                return truncate_single_line(&rendered, max_chars);
            }
        }
        if !map.is_empty() {
            let pairs: Vec<String> = map
                .iter()
                .take(3)
                .map(|(k, v)| match v {
                    serde_json::Value::String(s) => format!("{k}={}", truncate_single_line(s, 40)),
                    other => format!("{k}={other}"),
                })
                .collect();
            return truncate_single_line(&pairs.join(", "), max_chars);
        }
        return String::new();
    }
    truncate_single_line(raw, max_chars)
}

pub fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let single = s.replace("\r\n", "\n").replace('\n', " ↵ ");
    let mut chars = single.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}…")
    } else {
        taken
    }
}
