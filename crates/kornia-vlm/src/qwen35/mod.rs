//! Qwen3.5 vision language model.
//!
//! [`Qwen35Config`] reads the published `config.json` of the dense checkpoints.
//! [`Qwen35Tokenizer`] formats and encodes chats; [`parse_tool_calls`] reads the answers.
//! [`Qwen35Model`] runs the text decoder and gives the logits of the next token.
//!
//! ```no_run
//! use kornia_vlm::qwen35::*;
//!
//! let config = Qwen35Config::from_hub("Qwen/Qwen3.5-0.8B", None)?;
//! let chat = [Message::new(Role::User, "Hello")];
//! let prompt = Qwen35Tokenizer::format_chat(&chat, &[], &Default::default())?;
//! let ids = Qwen35Tokenizer::from_hub("Qwen/Qwen3.5-0.8B", None)?.encode(&prompt)?;
//! let model = Qwen35Model::from_hub("Qwen/Qwen3.5-0.8B", None)?;
//! let mut state = model.new_state(ids.len() + 64)?;
//! let logits = model.forward(&ids, &mut state)?;
//! let next = (0u32..).zip(logits).max_by(|a, b| a.1.total_cmp(b.1)).map(|(id, _)| id);
//! let _ = parse_tool_calls("<tool_call>\n<function=ping>\n</function>\n</tool_call>", &[])?;
//! # Ok::<(), Qwen35Error>(())
//! ```

mod attention;
mod config;
#[cfg(test)]
mod decoder_tests;
mod deltanet;
#[cfg(test)]
mod deltanet_tests;
mod model;
#[cfg(test)]
mod model_tests;
mod ops;
#[cfg(test)]
mod tests;
mod tokenizer;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by the vision encoder (#1950)")
)]
mod vision_ops;
#[cfg(test)]
mod vision_ops_tests;
mod weights;

use std::path::{Path, PathBuf};

pub use config::{LayerType, Qwen35Config, RopeParameters, TextConfig, VisionConfig};
pub use model::{Qwen35Model, Qwen35State};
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
    /// `config.json` or the index of the weight files is not the expected JSON.
    #[error("invalid model JSON")]
    Json(#[from] serde_json::Error),
    /// The configuration is unsupported or contradictory, or a buffer cannot be allocated.
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    /// The tokenizer is invalid, lacks a required token, or failed on its input.
    #[error("tokenizer error")]
    Tokenizer(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// The messages do not form a chat the model supports.
    #[error("invalid chat input: {0}")]
    InvalidChatInput(String),
    /// A weight file is corrupt, or a tensor is missing or does not match the configuration.
    #[error("invalid model weights")]
    Weights(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// The tokens do not fit in the state.
    #[error("{current} cached and {added} new tokens exceed the context length {max}")]
    ContextLengthExceeded {
        /// Tokens in the state.
        current: usize,
        /// Tokens to add.
        added: usize,
        /// Most tokens that the state can hold.
        max: usize,
    },
    /// The arguments do not fit the model or each other, or the state must be reset.
    #[error("invalid model input: {0}")]
    InvalidInput(String),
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
