use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AgentError;
use crate::types::{Message, Usage};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SessionRecord {
    Meta { id: String },
    Message { message: Message },
    Usage { usage: Usage },
}

#[derive(Debug, Clone)]
pub struct SessionSnapshot {
    pub id: String,
    pub messages: Vec<Message>,
    pub total_usage: Usage,
}

#[derive(Debug)]
pub struct Session {
    id: String,
    messages: Vec<Message>,
    total_usage: Usage,
    path: Option<PathBuf>,
}

impl Session {
    pub fn new(path: Option<PathBuf>) -> Result<Self, AgentError> {
        if let Some(ref p) = path {
            if p.exists() {
                return Self::load(p);
            }
        }
        let id = Uuid::new_v4().to_string();
        let session = Self {
            id: id.clone(),
            messages: Vec::new(),
            total_usage: Usage::default(),
            path,
        };
        if let Some(ref p) = session.path {
            session.append_record(p, &SessionRecord::Meta { id })?;
        }
        Ok(session)
    }

    fn load(path: &Path) -> Result<Self, AgentError> {
        let file = fs::File::open(path)
            .map_err(|e| AgentError::Session(format!("open {}: {e}", path.display())))?;
        let reader = BufReader::new(file);
        let mut id = Uuid::new_v4().to_string();
        let mut messages = Vec::new();
        let mut total_usage = Usage::default();

        for (idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| {
                AgentError::Session(format!("read {} line {}: {e}", path.display(), idx + 1))
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: SessionRecord = serde_json::from_str(trimmed).map_err(|e| {
                AgentError::Session(format!("parse {} line {}: {e}", path.display(), idx + 1))
            })?;
            match rec {
                SessionRecord::Meta { id: loaded_id } => id = loaded_id,
                SessionRecord::Message { message } => messages.push(message),
                SessionRecord::Usage { usage } => total_usage += usage,
            }
        }

        Ok(Self {
            id,
            messages,
            total_usage,
            path: Some(path.to_path_buf()),
        })
    }

    fn append_record(&self, path: &Path, rec: &SessionRecord) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| AgentError::Session(format!("create_dir_all: {e}")))?;
            }
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| AgentError::Session(format!("open for append: {e}")))?;
        let line = serde_json::to_string(rec)
            .map_err(|e| AgentError::Session(format!("serialize record: {e}")))?;
        writeln!(file, "{line}")
            .map_err(|e| AgentError::Session(format!("write record: {e}")))?;
        Ok(())
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn push_message(&mut self, msg: Message) -> Result<(), AgentError> {
        if let Some(ref p) = self.path {
            self.append_record(
                p,
                &SessionRecord::Message {
                    message: msg.clone(),
                },
            )?;
        }
        self.messages.push(msg);
        Ok(())
    }

    pub fn add_usage(&mut self, usage: Usage) -> Result<(), AgentError> {
        if let Some(ref p) = self.path {
            self.append_record(p, &SessionRecord::Usage { usage })?;
        }
        self.total_usage += usage;
        Ok(())
    }

    pub fn clear(&mut self) {
        self.messages.clear();
        self.total_usage = Usage::default();
        self.id = Uuid::new_v4().to_string();
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
            let _ = self.append_record(
                p,
                &SessionRecord::Meta {
                    id: self.id.clone(),
                },
            );
        }
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            id: self.id.clone(),
            messages: self.messages.clone(),
            total_usage: self.total_usage,
        }
    }
}
