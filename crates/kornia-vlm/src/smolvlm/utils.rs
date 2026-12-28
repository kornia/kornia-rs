/// Configuration for the SmolVLM model
#[derive(Clone, Copy)]
pub struct SmolVlmConfig {
    pub seed: u64,
    pub temp: f64,
    pub top_p: f64,
    /// Penalty for tokens that were already used; `1.0` turns it off. Only applies when
    /// `do_sample` is `true`.
    ///
    /// It covers the whole token history, without a window: the prompt and every generated
    /// token fed back to the model. The history keeps earlier turns until
    /// [`SmolVlm::clear_context`](super::SmolVlm::clear_context) is called. Special tokens
    /// count too, including `<end_of_utterance>`, so a value above `1.0` can make replies
    /// longer.
    pub repeat_penalty: f32,
    pub do_sample: bool,
    pub debug: bool,
}

impl Default for SmolVlmConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            temp: 1.0,
            top_p: 0.8,
            repeat_penalty: 1.0,
            do_sample: true,
            debug: false,
        }
    }
}

/// Errors returned by [`super::SmolVlm`] model loading and inference.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum SmolVlmError {
    #[error("Failed to load model from Hugging Face Hub")]
    FailedToLoadModel(#[from] crate::HubError),

    #[error(transparent)]
    CandleError(#[from] candle_core::Error),

    #[error(transparent)]
    ImageError(#[from] kornia_image::ImageError),

    #[error(transparent)]
    TokenizerError(#[from] tokenizers::Error),

    #[error(transparent)]
    IoError(#[from] std::io::Error),

    #[error("Mismatched image count: found {tags} <image> tags but {images} images provided")]
    MismatchedImageCount { tags: usize, images: usize },

    #[error("Invalid logits detected: {0}")]
    InvalidLogits(String),

    #[error("Image process error: {0}")]
    ImageProcessError(String),
}
