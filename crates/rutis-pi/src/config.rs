use std::path::{Path, PathBuf};

use rutis_pi_llm::{LlmConfig, Protocol};
use rutis_pi_mcp::McpConfig;
use rutis_pi_rules::RulesConfig;
use rutis_pi_skills::SkillsConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub llm: LlmFileConfig,
    #[serde(default)]
    pub agent: AgentFileConfig,
    #[serde(default)]
    pub plugins: PluginsToggle,
    #[serde(default)]
    pub rules: RulesFileConfig,
    #[serde(default)]
    pub skills: SkillsFileConfig,
    #[serde(default)]
    pub mcp: McpConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmFileConfig {
    #[serde(default)]
    pub protocol: Protocol,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

fn default_max_retries() -> u32 {
    2
}

impl Default for LlmFileConfig {
    fn default() -> Self {
        Self {
            protocol: Protocol::OpenAi,
            base_url: None,
            api_key: None,
            api_key_env: None,
            model: None,
            max_tokens: None,
            temperature: None,
            max_retries: default_max_retries(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentFileConfig {
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub base_system_prompt: Option<String>,
    #[serde(default)]
    pub session_path: Option<PathBuf>,
    #[serde(default = "default_bash_timeout_secs")]
    pub bash_timeout_secs: u64,
}

fn default_max_steps() -> usize {
    32
}

fn default_bash_timeout_secs() -> u64 {
    60
}

impl Default for AgentFileConfig {
    fn default() -> Self {
        Self {
            max_steps: default_max_steps(),
            base_system_prompt: None,
            session_path: None,
            bash_timeout_secs: default_bash_timeout_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginsToggle {
    #[serde(default = "default_true")]
    pub tools: bool,
    #[serde(default = "default_true")]
    pub rules: bool,
    #[serde(default = "default_true")]
    pub skills: bool,
    #[serde(default = "default_true")]
    pub mcp: bool,
}

fn default_true() -> bool {
    true
}

impl Default for PluginsToggle {
    fn default() -> Self {
        Self {
            tools: true,
            rules: true,
            skills: true,
            mcp: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulesFileConfig {
    #[serde(default = "default_true")]
    pub include_global: bool,
    #[serde(default)]
    pub filenames: Option<Vec<String>>,
    #[serde(default)]
    pub extra_paths: Vec<PathBuf>,
    #[serde(default)]
    pub max_file_bytes: Option<usize>,
    #[serde(default)]
    pub max_total_bytes: Option<usize>,
    #[serde(default = "default_true")]
    pub refresh_on_step: bool,
}

impl Default for RulesFileConfig {
    fn default() -> Self {
        Self {
            include_global: true,
            filenames: None,
            extra_paths: Vec::new(),
            max_file_bytes: None,
            max_total_bytes: None,
            refresh_on_step: true,
        }
    }
}

impl RulesFileConfig {
    pub fn into_rules_config(self, cwd: PathBuf) -> RulesConfig {
        let mut cfg = RulesConfig {
            cwd,
            include_global: self.include_global,
            extra_paths: self.extra_paths,
            refresh_on_step: self.refresh_on_step,
            ..Default::default()
        };
        if let Some(names) = self.filenames {
            cfg.filenames = names;
        }
        if let Some(m) = self.max_file_bytes {
            cfg.max_file_bytes = m;
        }
        if let Some(m) = self.max_total_bytes {
            cfg.max_total_bytes = m;
        }
        cfg
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillsFileConfig {
    #[serde(default = "default_true")]
    pub include_global: bool,
    #[serde(default)]
    pub extra_dirs: Vec<PathBuf>,
    #[serde(default = "default_true")]
    pub refresh_on_step: bool,
}

impl Default for SkillsFileConfig {
    fn default() -> Self {
        Self {
            include_global: true,
            extra_dirs: Vec::new(),
            refresh_on_step: true,
        }
    }
}

impl SkillsFileConfig {
    pub fn into_skills_config(self, cwd: PathBuf) -> SkillsConfig {
        SkillsConfig {
            cwd,
            include_global: self.include_global,
            extra_dirs: self.extra_dirs,
            refresh_on_step: self.refresh_on_step,
        }
    }
}

impl AppConfig {
    pub fn load(explicit: Option<&Path>, cwd: &Path) -> Result<(Self, Option<PathBuf>), String> {
        let chosen = if let Some(p) = explicit {
            if !p.is_file() {
                return Err(format!("config file not found: {}", p.display()));
            }
            Some(p.to_path_buf())
        } else {
            let local = cwd.join(".rutis-pi").join("config.toml");
            if local.is_file() {
                Some(local)
            } else if let Some(home) = dirs::home_dir() {
                let global = home.join(".rutis-pi").join("config.toml");
                if global.is_file() {
                    Some(global)
                } else {
                    None
                }
            } else {
                None
            }
        };

        let Some(path) = chosen else {
            return Ok((Self::default(), None));
        };

        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let parsed: Self = toml::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        Ok((parsed, Some(path)))
    }

    pub fn resolve_llm(
        &self,
        cli_protocol: Option<Protocol>,
        cli_base_url: Option<String>,
        cli_api_key: Option<String>,
        cli_model: Option<String>,
    ) -> LlmConfig {
        let protocol = cli_protocol.unwrap_or(self.llm.protocol);

        let base_url = cli_base_url
            .or_else(|| self.llm.base_url.clone())
            .or_else(|| std::env::var("RUTIS_PI_BASE_URL").ok())
            .or_else(|| match protocol {
                Protocol::OpenAi => std::env::var("OPENAI_BASE_URL").ok(),
                Protocol::Anthropic => std::env::var("ANTHROPIC_BASE_URL").ok(),
            })
            .unwrap_or_else(|| match protocol {
                Protocol::OpenAi => "https://api.openai.com/v1".into(),
                Protocol::Anthropic => "https://api.anthropic.com".into(),
            });

        let api_key = cli_api_key
            .or_else(|| self.llm.api_key.clone())
            .or_else(|| {
                self.llm
                    .api_key_env
                    .as_deref()
                    .and_then(|k| std::env::var(k).ok())
            })
            .or_else(|| std::env::var("RUTIS_PI_API_KEY").ok())
            .or_else(|| match protocol {
                Protocol::OpenAi => std::env::var("OPENAI_API_KEY").ok(),
                Protocol::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
            })
            .unwrap_or_default();

        let model = cli_model
            .or_else(|| self.llm.model.clone())
            .or_else(|| std::env::var("RUTIS_PI_MODEL").ok())
            .unwrap_or_else(|| match protocol {
                Protocol::OpenAi => "gpt-4o-mini".into(),
                Protocol::Anthropic => "claude-sonnet-4-20250514".into(),
            });

        LlmConfig {
            protocol,
            base_url,
            api_key,
            model,
            max_tokens: self.llm.max_tokens,
            temperature: self.llm.temperature,
            max_retries: self.llm.max_retries,
        }
    }
}
