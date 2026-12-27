//! Qwen3.5 vision language model.
//!
//! [`Qwen35Config`] reads the published `config.json` of the dense checkpoints.
//!
//! ```no_run
//! use kornia_vlm::qwen35::{Qwen35Config, Qwen35Error};
//!
//! let config = Qwen35Config::from_hub("Qwen/Qwen3.5-0.8B", None)?;
//! # Ok::<(), Qwen35Error>(())
//! ```

mod config;
#[cfg(test)]
mod tests;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by Qwen35Model in PR 2 (#1950)")
)]
mod weights;

use std::path::{Path, PathBuf};

pub use config::{LayerType, Qwen35Config, RopeParameters, TextConfig, VisionConfig};

/// Error returned when loading Qwen3.5 model files.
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
}

/// Attaches `path` to an I/O error.
fn io_error(path: &Path) -> impl Fn(std::io::Error) -> Qwen35Error + '_ {
    move |source| Qwen35Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
