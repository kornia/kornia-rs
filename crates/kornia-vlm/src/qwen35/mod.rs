//! Qwen3.5 vision language model.
//!
//! [`Qwen35Config`] reads the published `config.json` of the dense checkpoints.
//! [`Qwen35Tokenizer`] formats and encodes chats; [`parse_tool_calls`] reads the answers.
//!
//! ```no_run
//! use kornia_vlm::qwen35::*;
//!
//! let config = Qwen35Config::from_hub("Qwen/Qwen3.5-0.8B", None)?;
//! let chat = [Message::new(Role::User, "Hello")];
//! let prompt = Qwen35Tokenizer::format_chat(&chat, &[], &Default::default())?;
//! let ids = Qwen35Tokenizer::from_hub("Qwen/Qwen3.5-0.8B", None)?.encode(&prompt)?;
//! let _ = parse_tool_calls("<tool_call>\n<function=ping>\n</function>\n</tool_call>", &[])?;
//! # Ok::<(), Qwen35Error>(())
//! ```

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by Qwen35Model in PR 2 (#1950)")
)]
mod attention;
mod config;
#[cfg(test)]
mod decoder_tests;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by Qwen35Model in PR 2 (#1950)")
)]
mod deltanet;
#[cfg(test)]
mod deltanet_tests;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by Qwen35Model in PR 2 (#1950)")
)]
mod ops;
#[cfg(test)]
mod tests;
mod tokenizer;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by Qwen35Model in PR 2 (#1950)")
)]
mod weights;

use std::path::{Path, PathBuf};

pub use config::{LayerType, Qwen35Config, RopeParameters, TextConfig, VisionConfig};
pub use tokenizer::{parse_tool_calls, ChatTemplateOptions, ContentPart, Message, ParsedOutput};
pub use tokenizer::{Qwen35Tokenizer, Role, ToolCall, ToolDefinition};

/// Error loading model files, formatting chats, encoding or decoding text, or parsing tool calls.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Qwen35Error {
    /// A file could not be downloaded or resolved from the Hugging Face Hub.
    #[error("failed to load model from Hugging Face Hub")]
    Hub(#[from] crate::HubError),
    /// A model file could not be read.
    #[error("cannot read {}", path.display())]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// `config.json` is not the expected JSON.
    #[error("invalid model JSON")]
    Json(#[from] serde_json::Error),
    /// The configuration has values that are unsupported or contradict each other.
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    /// The tokenizer is invalid, lacks a required token, or failed on its input.
    #[error("tokenizer error")]
    Tokenizer(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// The messages do not form a chat the model supports.
    #[error("invalid chat input: {0}")]
    InvalidChatInput(String),
    /// A completion has malformed tool call or reasoning tags.
    #[error("invalid tool call: {0}")]
    InvalidToolCall(String),
}

/// Attaches `path` to an I/O error.
fn io_error(path: &Path) -> impl Fn(std::io::Error) -> Qwen35Error + '_ {
    move |source| Qwen35Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
