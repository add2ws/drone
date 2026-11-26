use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("http error: {0}")]
    Http(String),

    #[error("api error ({status}): {body}")]
    Api { status: u16, body: String },

    #[error("stream parse error: {0}")]
    Parse(String),

    #[error("request cancelled")]
    Cancelled,

    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Error)]
pub enum AgentError {
    #[error("llm error: {0}")]
    Llm(#[from] LlmError),

    #[error("rutis error: {0}")]
    Rutis(#[from] rutis::Error),

    #[error("max steps ({0}) reached without final response")]
    MaxStepsReached(usize),

    #[error("turn cancelled")]
    Cancelled,

    #[error("step aborted: {0}")]
    Aborted(String),

    #[error("session error: {0}")]
    Session(String),

    #[error("{0}")]
    Other(String),
}
