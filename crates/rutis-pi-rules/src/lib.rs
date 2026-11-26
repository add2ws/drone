//! rutis-pi-rules: automatic rule file discovery & system prompt injection plugin.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use rutis::{Ctx, Plugin};
use rutis_pi_core::{AgentPreStep, SystemBlock};
use serde::{Deserialize, Serialize};
use tracing::warn;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulesConfig {
    /// Working directory to scan upwards from (up to git root).
    pub cwd: PathBuf,
    /// Include global user rules (e.g. `~/.rutis-pi/AGENTS.md`).
    #[serde(default = "default_true")]
    pub include_global: bool,
    /// Filenames to look for in each ancestor directory (ordered by priority).
    #[serde(default = "default_filenames")]
    pub filenames: Vec<String>,
    /// Extra rule files or directories to include.
    #[serde(default)]
    pub extra_paths: Vec<PathBuf>,
    /// Maximum bytes kept per rule file.
    #[serde(default = "default_max_file_bytes")]
    pub max_file_bytes: usize,
    /// Maximum total bytes across all rule files.
    #[serde(default = "default_max_total_bytes")]
    pub max_total_bytes: usize,
    /// Refresh rules from disk on every `AgentPreStep`.
    #[serde(default = "default_true")]
    pub refresh_on_step: bool,
}

fn default_true() -> bool {
    true
}

fn default_filenames() -> Vec<String> {
    vec![
        "AGENTS.md".into(),
        "CLAUDE.md".into(),
        ".rutis-pi/rules.md".into(),
    ]
}

fn default_max_file_bytes() -> usize {
    32 * 1024
}

fn default_max_total_bytes() -> usize {
    128 * 1024
}

impl Default for RulesConfig {
    fn default() -> Self {
        Self {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            include_global: true,
            filenames: default_filenames(),
            extra_paths: Vec::new(),
            max_file_bytes: default_max_file_bytes(),
            max_total_bytes: default_max_total_bytes(),
            refresh_on_step: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedRule {
    pub path: PathBuf,
    pub display_path: String,
    pub content: String,
    pub truncated: bool,
}

/// Service exposed by `RulesPlugin` so TUI / CLI / other plugins can inspect or reload rules.
pub struct RulesService {
    config: RulesConfig,
    loaded: RwLock<Vec<LoadedRule>>,
}

impl RulesService {
    pub fn new(config: RulesConfig) -> Self {
        let initial = discover_rules(&config);
        Self {
            config,
            loaded: RwLock::new(initial),
        }
    }

    pub fn list(&self) -> Vec<LoadedRule> {
        self.loaded.read().unwrap().clone()
    }

    pub fn reload(&self) -> Vec<LoadedRule> {
        let fresh = discover_rules(&self.config);
        *self.loaded.write().unwrap() = fresh.clone();
        fresh
    }

    pub fn render_system_block(&self) -> Option<SystemBlock> {
        let rules = if self.config.refresh_on_step {
            self.reload()
        } else {
            self.list()
        };
        if rules.is_empty() {
            return None;
        }

        let mut out = String::from(
            "The following project and user instruction files apply to this workspace:\n",
        );
        for rule in &rules {
            out.push_str("\n<rule_file path=\"");
            out.push_str(&rule.display_path);
            out.push_str("\">\n");
            out.push_str(rule.content.trim());
            if rule.truncated {
                out.push_str("\n... [truncated]");
            }
            out.push_str("\n</rule_file>\n");
        }
        Some(SystemBlock::new("rules", out))
    }
}

pub struct RulesPlugin {
    config: RulesConfig,
}

impl RulesPlugin {
    pub fn new(config: RulesConfig) -> Self {
        Self { config }
    }
}

impl Plugin for RulesPlugin {
    type Deps = ();

    async fn apply(&self, ctx: &Ctx, _: ()) -> rutis::Result {
        ctx.provide(RulesService::new(self.config.clone()))?;
        let svc = ctx
            .get::<RulesService>()
            .expect("RulesService just provided");

        ctx.on::<AgentPreStep>(move |_event, call| {
            let svc = svc.clone();
            async move {
                let mut payload = call.next().await?.unwrap_or_default();
                if let Some(block) = svc.render_system_block() {
                    payload.system_blocks.push(block);
                }
                Ok(Some(payload))
            }
        })?;

        Ok(())
    }
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn ancestor_chain(cwd: &Path) -> Vec<PathBuf> {
    let canonical_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let stop_at = find_git_root(&canonical_cwd);

    let mut dirs = Vec::new();
    let mut cur = Some(canonical_cwd.as_path());
    while let Some(dir) = cur {
        dirs.push(dir.to_path_buf());
        if stop_at.as_deref() == Some(dir) {
            break;
        }
        cur = dir.parent();
    }
    // Parent-most first, cwd last (more specific rules appear later).
    dirs.reverse();
    dirs
}

fn collect_candidate_paths(config: &RulesConfig) -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    if config.include_global {
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join(".rutis-pi").join("AGENTS.md"));
            candidates.push(home.join(".config").join("rutis-pi").join("AGENTS.md"));
        }
    }

    for dir in ancestor_chain(&config.cwd) {
        for name in &config.filenames {
            candidates.push(dir.join(name));
        }
        let rules_dir = dir.join(".rutis-pi").join("rules");
        if rules_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&rules_dir) {
                let mut md_files: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
                    })
                    .collect();
                md_files.sort();
                candidates.extend(md_files);
            }
        }
    }

    for extra in &config.extra_paths {
        let p = if extra.is_absolute() {
            extra.clone()
        } else {
            config.cwd.join(extra)
        };
        if p.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&p) {
                let mut md_files: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|f| {
                        f.is_file()
                            && f.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
                    })
                    .collect();
                md_files.sort();
                candidates.extend(md_files);
            }
        } else {
            candidates.push(p);
        }
    }

    candidates
}

fn truncate_utf8(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_owned(), true)
}

pub fn discover_rules(config: &RulesConfig) -> Vec<LoadedRule> {
    let candidates = collect_candidate_paths(config);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut total_bytes = 0usize;

    let canonical_cwd = config
        .cwd
        .canonicalize()
        .unwrap_or_else(|_| config.cwd.clone());

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        let canonical = match path.canonicalize() {
            Ok(c) => c,
            Err(_) => continue,
        };
        if !seen.insert(canonical.clone()) {
            continue;
        }
        if total_bytes >= config.max_total_bytes {
            break;
        }

        let raw = match std::fs::read_to_string(&canonical) {
            Ok(s) => s,
            Err(e) => {
                warn!("failed to read rule file {}: {e}", canonical.display());
                continue;
            }
        };
        if raw.trim().is_empty() {
            continue;
        }

        let remaining = config.max_total_bytes.saturating_sub(total_bytes);
        let budget = config.max_file_bytes.min(remaining);
        let (content, truncated) = truncate_utf8(&raw, budget);
        total_bytes = total_bytes.saturating_add(content.len());

        let display_path = canonical
            .strip_prefix(&canonical_cwd)
            .map(|rel| rel.display().to_string())
            .unwrap_or_else(|_| canonical.display().to_string());

        out.push(LoadedRule {
            path: canonical,
            display_path,
            content,
            truncated,
        });
    }

    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use rutis::host::CtxHost;
    use rutis_pi_core::{
        Agent, AgentConfig, AgentDriverPlugin, ScriptedLlm, ScriptedLlmPlugin, ToolRegistryPlugin,
    };
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn rules_plugin_discovers_hierarchy_injects_and_disposes_cleanly() {
        let dir = tempdir().unwrap();
        let repo = dir.path();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(repo.join("AGENTS.md"), "ROOT_RULE_ALPHA").unwrap();

        let sub = repo.join("packages/app");
        std::fs::create_dir_all(sub.join(".rutis-pi/rules")).unwrap();
        std::fs::write(sub.join("AGENTS.md"), "SUB_RULE_BETA").unwrap();
        std::fs::write(
            sub.join(".rutis-pi/rules/01-style.md"),
            "EXTRA_STYLE_RULE_GAMMA",
        )
        .unwrap();

        let root = Ctx::root().unwrap();
        let llm = Arc::new(ScriptedLlm::new("test-model"));
        llm.push_text("ok1");
        llm.push_text("ok2");

        let t = Duration::from_secs(5);
        root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
        root.plugin(ScriptedLlmPlugin::new(llm.clone()))
            .running(t)
            .await
            .unwrap();
        let rules_fiber = root.plugin(RulesPlugin::new(RulesConfig {
            cwd: sub.clone(),
            include_global: false,
            ..Default::default()
        }));
        rules_fiber.running(t).await.unwrap();
        root.plugin(AgentDriverPlugin::new(AgentConfig::default()))
            .running(t)
            .await
            .unwrap();

        let svc = root.get::<RulesService>().unwrap();
        assert_eq!(svc.list().len(), 3);

        let agent = root.get::<dyn Agent>().unwrap();
        agent.followup("hello".into()).await.unwrap();

        let reqs = llm.recorded_requests();
        let sys = reqs[0].combined_system_prompt();
        let pos_root = sys.find("ROOT_RULE_ALPHA").expect("root rule injected");
        let pos_sub = sys.find("SUB_RULE_BETA").expect("sub rule injected");
        let pos_extra = sys
            .find("EXTRA_STYLE_RULE_GAMMA")
            .expect("extra rule injected");
        assert!(pos_root < pos_sub && pos_sub < pos_extra);

        // Dispose rules plugin -> next turn should NOT contain any rule content.
        rules_fiber.dispose().await.unwrap();
        assert!(root.get::<RulesService>().is_none());

        agent.followup("again".into()).await.unwrap();
        let reqs = llm.recorded_requests();
        let sys2 = reqs[1].combined_system_prompt();
        assert!(!sys2.contains("ROOT_RULE_ALPHA"));
        assert!(!sys2.contains("SUB_RULE_BETA"));

        root.shutdown().await.unwrap();
    }
}
