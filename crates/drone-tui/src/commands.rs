//! Slash command catalog and interactive popup palette state.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandDef {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub description: &'static str,
    pub category: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommandDef] = &[
    SlashCommandDef {
        name: "/help",
        aliases: &[],
        description: "Show commands and keyboard shortcuts",
        category: "general",
    },
    SlashCommandDef {
        name: "/tools",
        aliases: &[],
        description: "List registered tools (builtin / skill / mcp)",
        category: "plugins",
    },
    SlashCommandDef {
        name: "/rules",
        aliases: &[],
        description: "Reload and list auto-injected rule files",
        category: "plugins",
    },
    SlashCommandDef {
        name: "/skills",
        aliases: &[],
        description: "Reload and list discovered skills",
        category: "plugins",
    },
    SlashCommandDef {
        name: "/mcp",
        aliases: &[],
        description: "Show MCP server connection statuses",
        category: "plugins",
    },
    SlashCommandDef {
        name: "/clear",
        aliases: &[],
        description: "Reset conversation history",
        category: "session",
    },
    SlashCommandDef {
        name: "/quit",
        aliases: &["/exit"],
        description: "Exit drone",
        category: "session",
    },
];

/// Stateful filter & selection model for the `/` command popup palette.
#[derive(Debug, Default)]
pub struct CommandPalette {
    /// Whether the user explicitly dismissed the popup for the current input.
    dismissed: bool,
    /// Filtered indices into `SLASH_COMMANDS`.
    matches: Vec<usize>,
    /// Currently highlighted index inside `matches`.
    selected: usize,
    /// Snapshot of the last input string synced.
    last_query: String,
}

impl CommandPalette {
    pub fn new() -> Self {
        Self::default()
    }

    /// Synchronize palette visibility and filtered items with the current input buffer.
    pub fn sync_with_input(&mut self, input: &str) {
        if input != self.last_query {
            self.last_query = input.to_owned();
            // Typing or editing re-enables the popup and resets selection to the top match.
            self.dismissed = false;
            self.selected = 0;
        }

        if !should_trigger_palette(input) {
            self.matches.clear();
            self.selected = 0;
            return;
        }

        let query = input.trim().to_ascii_lowercase();
        let needle = query.trim_start_matches('/');

        let mut prefix_hits = Vec::new();
        let mut fuzzy_hits = Vec::new();

        for (idx, cmd) in SLASH_COMMANDS.iter().enumerate() {
            let cmd_body = cmd.name.trim_start_matches('/');
            if needle.is_empty()
                || cmd_body.starts_with(needle)
                || cmd
                    .aliases
                    .iter()
                    .any(|a| a.trim_start_matches('/').starts_with(needle))
            {
                prefix_hits.push(idx);
            } else if cmd_body.contains(needle)
                || cmd.description.to_ascii_lowercase().contains(needle)
                || cmd.category.to_ascii_lowercase().contains(needle)
            {
                fuzzy_hits.push(idx);
            }
        }

        prefix_hits.extend(fuzzy_hits);
        self.matches = prefix_hits;
        if self.matches.is_empty() {
            self.selected = 0;
        } else if self.selected >= self.matches.len() {
            self.selected = self.matches.len() - 1;
        }
    }

    /// Whether the popup should be rendered right now.
    pub fn is_open(&self) -> bool {
        !self.dismissed && should_trigger_palette(&self.last_query)
    }

    pub fn dismiss(&mut self) {
        self.dismissed = true;
    }

    pub fn move_up(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        if self.selected == 0 {
            self.selected = self.matches.len() - 1;
        } else {
            self.selected -= 1;
        }
    }

    pub fn move_down(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        self.selected = (self.selected + 1) % self.matches.len();
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn items(&self) -> Vec<&'static SlashCommandDef> {
        self.matches
            .iter()
            .filter_map(|&idx| SLASH_COMMANDS.get(idx))
            .collect()
    }

    pub fn selected_command(&self) -> Option<&'static SlashCommandDef> {
        self.matches
            .get(self.selected)
            .and_then(|&idx| SLASH_COMMANDS.get(idx))
    }
}

/// Trigger when the input is a single-line slash command prefix (no whitespace yet).
pub fn should_trigger_palette(input: &str) -> bool {
    if !input.starts_with('/') {
        return false;
    }
    !input.contains('\n') && !input.contains(' ') && !input.contains('\t')
}
