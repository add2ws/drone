//! rutis-pi-skills: SKILL.md discovery, catalog injection, and on-demand `skill` tool plugin.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use futures::future::BoxFuture;
use rutis::{Ctx, Plugin};
use rutis_pi_core::{
    AgentPreStep, SystemBlock, ToolHandler, ToolOutput, ToolRegistry, ToolSource, ToolSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tracing::warn;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillsConfig {
    pub cwd: PathBuf,
    #[serde(default = "default_true")]
    pub include_global: bool,
    #[serde(default)]
    pub extra_dirs: Vec<PathBuf>,
    #[serde(default = "default_true")]
    pub refresh_on_step: bool,
}

fn default_true() -> bool {
    true
}

impl Default for SkillsConfig {
    fn default() -> Self {
        Self {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            include_global: true,
            extra_dirs: Vec::new(),
            refresh_on_step: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub dir: PathBuf,
    pub file_path: PathBuf,
    pub body: String,
}

#[derive(Debug, Default, Deserialize)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
}

/// Service exposed by `SkillsPlugin` for inspecting / reloading discovered skills.
pub struct SkillsService {
    config: SkillsConfig,
    skills: RwLock<BTreeMap<String, SkillEntry>>,
}

impl SkillsService {
    pub fn new(config: SkillsConfig) -> Self {
        let initial = discover_skills(&config);
        Self {
            config,
            skills: RwLock::new(initial),
        }
    }

    pub fn list(&self) -> Vec<SkillEntry> {
        self.skills.read().unwrap().values().cloned().collect()
    }

    pub fn get(&self, name: &str) -> Option<SkillEntry> {
        self.skills.read().unwrap().get(name).cloned()
    }

    pub fn reload(&self) -> Vec<SkillEntry> {
        let fresh = discover_skills(&self.config);
        let list: Vec<_> = fresh.values().cloned().collect();
        *self.skills.write().unwrap() = fresh;
        list
    }

    pub fn render_catalog_block(&self) -> Option<SystemBlock> {
        let entries = if self.config.refresh_on_step {
            self.reload()
        } else {
            self.list()
        };
        if entries.is_empty() {
            return None;
        }

        let mut out = String::from(
            "The following reusable skills are available. When a user request matches a skill, call the `skill` tool with its exact name before taking task actions:\n\n<available_skills>\n",
        );
        for s in &entries {
            out.push_str("- `");
            out.push_str(&s.name);
            out.push_str("`: ");
            out.push_str(&s.description);
            out.push('\n');
        }
        out.push_str("</available_skills>");
        Some(SystemBlock::new("skills", out))
    }
}

struct LoadSkillTool {
    svc: Arc<SkillsService>,
}

impl ToolHandler for LoadSkillTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "skill".into(),
            description: "Load the full instructions for an available skill by exact name.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact name of the skill from <available_skills>."
                    }
                },
                "required": ["name"]
            }),
        }
    }

    fn source(&self) -> ToolSource {
        ToolSource::Skill
    }

    fn execute<'a>(
        &'a self,
        input: Value,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let Some(name) = input.get("name").and_then(Value::as_str) else {
                return ToolOutput::err("missing required string parameter 'name'");
            };
            let Some(entry) = self.svc.get(name) else {
                let available: Vec<String> = self
                    .svc
                    .list()
                    .into_iter()
                    .map(|s| s.name)
                    .collect();
                return ToolOutput::err(format!(
                    "unknown skill '{name}'. available skills: [{}]",
                    available.join(", ")
                ));
            };
            ToolOutput::ok(format!(
                "<skill_content name=\"{}\" base_dir=\"{}\">\n{}\n</skill_content>",
                entry.name,
                entry.dir.display(),
                entry.body.trim()
            ))
        })
    }
}

pub struct SkillsPlugin {
    config: SkillsConfig,
}

impl SkillsPlugin {
    pub fn new(config: SkillsConfig) -> Self {
        Self { config }
    }
}

impl Plugin for SkillsPlugin {
    type Deps = Arc<ToolRegistry>;

    async fn apply(&self, ctx: &Ctx, reg: Arc<ToolRegistry>) -> rutis::Result {
        ctx.provide(SkillsService::new(self.config.clone()))?;
        let svc = ctx
            .get::<SkillsService>()
            .expect("SkillsService just provided");

        reg.register_scoped(ctx, Arc::new(LoadSkillTool { svc: svc.clone() }))?;

        ctx.on::<AgentPreStep>(move |_event, call| {
            let svc = svc.clone();
            async move {
                let mut payload = call.next().await?.unwrap_or_default();
                if let Some(block) = svc.render_catalog_block() {
                    payload.system_blocks.push(block);
                }
                Ok(Some(payload))
            }
        })?;

        Ok(())
    }
}

fn parse_skill_markdown(raw: &str, dir_name: &str) -> (String, String, String) {
    let trimmed = raw.trim_start_matches('\u{feff}');
    if let Some(rest) = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n")) {
        if let Some(end_idx) = rest.find("\n---") {
            let yaml_part = &rest[..end_idx];
            let after_marker = &rest[end_idx + 4..];
            let body = after_marker
                .strip_prefix("\r\n")
                .or_else(|| after_marker.strip_prefix('\n'))
                .unwrap_or(after_marker)
                .to_owned();

            if let Ok(fm) = serde_yaml::from_str::<Frontmatter>(yaml_part) {
                let name = fm
                    .name
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| dir_name.to_owned());
                let desc = fm
                    .description
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| fallback_description(&body));
                return (name, desc, body);
            }
        }
    }

    (
        dir_name.to_owned(),
        fallback_description(trimmed),
        trimmed.to_owned(),
    )
}

fn fallback_description(body: &str) -> String {
    body.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| l.trim_start_matches('#').trim().to_owned())
        .unwrap_or_else(|| "No description provided.".into())
}

fn scan_skill_root(root: &Path, out: &mut BTreeMap<String, SkillEntry>) {
    if !root.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    for dir in subdirs {
        let skill_file = dir.join("SKILL.md");
        if !skill_file.is_file() {
            continue;
        }
        let dir_name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unnamed");
        let raw = match std::fs::read_to_string(&skill_file) {
            Ok(s) => s,
            Err(e) => {
                warn!("failed to read {}: {e}", skill_file.display());
                continue;
            }
        };
        let (name, description, body) = parse_skill_markdown(&raw, dir_name);
        out.insert(
            name.clone(),
            SkillEntry {
                name,
                description,
                dir,
                file_path: skill_file,
                body,
            },
        );
    }
}

pub fn discover_skills(config: &SkillsConfig) -> BTreeMap<String, SkillEntry> {
    let mut roots = Vec::new();
    if config.include_global {
        if let Some(home) = dirs::home_dir() {
            roots.push(home.join(".rutis-pi").join("skills"));
        }
    }
    roots.push(config.cwd.join(".agents").join("skills"));
    roots.push(config.cwd.join(".rutis-pi").join("skills"));
    for extra in &config.extra_dirs {
        if extra.is_absolute() {
            roots.push(extra.clone());
        } else {
            roots.push(config.cwd.join(extra));
        }
    }

    let mut map = BTreeMap::new();
    for root in roots {
        scan_skill_root(&root, &mut map);
    }
    map
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rutis::host::CtxHost;
    use rutis_pi_core::{
        Agent, AgentConfig, AgentDriverPlugin, ScriptedLlm, ScriptedLlmPlugin, ToolRegistryPlugin,
    };
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn skills_plugin_injects_catalog_loads_skill_and_disposes() {
        let dir = tempdir().unwrap();
        let skill_dir = dir.path().join(".rutis-pi/skills/git-release");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: git-release\ndescription: Prepare a tagged git release.\n---\n# Steps\n1. Run cargo test\n2. Tag v1.0.0\n",
        )
        .unwrap();

        let root = Ctx::root().unwrap();
        let llm = Arc::new(ScriptedLlm::new("test-model"));
        llm.push_tool_call("c1", "skill", r#"{"name":"git-release"}"#);
        llm.push_text("Release instructions loaded.");
        llm.push_text("After dispose.");

        let t = Duration::from_secs(5);
        root.plugin(ToolRegistryPlugin).running(t).await.unwrap();
        root.plugin(ScriptedLlmPlugin::new(llm.clone()))
            .running(t)
            .await
            .unwrap();
        let skills_fiber = root.plugin(SkillsPlugin::new(SkillsConfig {
            cwd: dir.path().to_path_buf(),
            include_global: false,
            ..Default::default()
        }));
        skills_fiber.running(t).await.unwrap();
        root.plugin(AgentDriverPlugin::new(AgentConfig::default()))
            .running(t)
            .await
            .unwrap();

        let agent = root.get::<dyn Agent>().unwrap();
        let out = agent.followup("make a release".into()).await.unwrap();
        assert_eq!(out.final_text, "Release instructions loaded.");

        let reqs = llm.recorded_requests();
        assert!(reqs[0].combined_system_prompt().contains("git-release"));
        assert!(reqs[0].combined_system_prompt().contains("Prepare a tagged git release."));
        assert!(reqs[0].tools.iter().any(|t| t.name == "skill"));
        // Second step should have received the tool result containing the SKILL.md body
        let second_req_json = serde_json::to_string(&reqs[1].messages).unwrap();
        assert!(second_req_json.contains("Tag v1.0.0"));

        // Dispose skills plugin -> tool and catalog both disappear
        skills_fiber.dispose().await.unwrap();
        assert!(root.get::<SkillsService>().is_none());
        let reg = root.get::<ToolRegistry>().unwrap();
        assert!(reg.get("skill").is_none());

        agent.followup("after".into()).await.unwrap();
        let reqs = llm.recorded_requests();
        assert!(!reqs[2].combined_system_prompt().contains("git-release"));

        root.shutdown().await.unwrap();
    }
}
