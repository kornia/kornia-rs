mod model;
#[cfg(test)]
mod tests;
mod token_output_stream;
mod utils;

use crate::{hub::HubClient, HubError};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::paligemma::{Config, Model};
use kornia_image::Image;
use kornia_imgproc::{interpolation::InterpolationMode, resize::resize_fast_rgb};
use model::{TextGeneration, TextGenerationConfig};
use std::path::PathBuf;
use tokenizers::Tokenizer;
use utils::hub_load_safetensors;

/// Errors returned by [`Paligemma`] model loading and inference.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum PaligemmaError {
    #[error("Failed to load model from Hugging Face Hub")]
    FailedToLoadModel(#[from] HubError),

    /// A downloaded shard resolved outside the Hub snapshot commit of the index file.
    #[error("shard {} is not from the same commit as {}", .0.display(), .1.display())]
    SnapshotMismatch(PathBuf, PathBuf),

    #[error(transparent)]
    CandleError(#[from] candle_core::Error),

    #[error(transparent)]
    ImageError(#[from] kornia_image::ImageError),

    #[error(transparent)]
    TokenizerError(#[from] tokenizers::Error),

    #[error(transparent)]
    IoError(#[from] std::io::Error),

    #[error("Cannot find the <eos> token")]
    EosTokenNotFound,
}

/// Configuration for the Paligemma model
pub struct PaligemmaConfig {
    pub seed: u64,
    pub temp: Option<f64>,
    pub top_p: Option<f64>,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
}

impl From<PaligemmaConfig> for TextGenerationConfig {
    fn from(config: PaligemmaConfig) -> Self {
        TextGenerationConfig {
            seed: config.seed,
            temp: config.temp,
            top_p: config.top_p,
            repeat_penalty: config.repeat_penalty,
            repeat_last_n: config.repeat_last_n,
        }
    }
}

impl Default for PaligemmaConfig {
    fn default() -> Self {
        Self {
            seed: 299792458,
            temp: Some(0.7),
            top_p: Some(0.9),
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

/// The Paligemma model
///
/// This struct contains the Google Paligemma model for text generation from an image
/// and a given text prompt.
///
/// NOTE: to run the model with Cuda, you need to pass the `--features cuda` flag to the `cargo run` command.
pub struct Paligemma {
    pipeline: TextGeneration,
    img_buf: Image<u8, 3>,
    dtype: DType,
}

impl Paligemma {
    /// Create a new Paligemma model
    ///
    /// # Arguments
    ///
    /// * `config` - The configuration for the Paligemma model
    ///
    /// # Returns
    pub fn new(config: PaligemmaConfig) -> Result<Self, PaligemmaError> {
        use crate::device::get_device_and_dtype;
        let (device, dtype) = get_device_and_dtype();
        let (model, tokenizer) = Self::load_model(dtype, &device)?;
        let img_buf = Image::from_size_val([224, 224].into(), 0)?;
        let pipeline = TextGeneration::new(model, tokenizer, device, config.into());

        Ok(Self {
            pipeline,
            img_buf,
            dtype,
        })
    }

    /// Run the inference of the Paligemma model
    ///
    /// # Arguments
    ///
    /// * `image` - The rgb8 image to generate a caption for with shape [H, W, 3]
    /// * `prompt` - The prompt to generate a caption for
    /// * `sample_len` - The length of the generated caption
    /// * `stdout_debug` - Whether to print the debug information to the stdout
    ///
    /// # Returns
    ///
    /// * `caption` - The generated caption
    pub fn inference(
        &mut self,
        image: &Image<u8, 3>,
        prompt: &str,
        sample_len: usize,
        stdout_debug: bool,
    ) -> Result<String, PaligemmaError> {
        // resize image to 224x224
        resize_fast_rgb(image, &mut self.img_buf, InterpolationMode::Bilinear)?;

        // convert to tensor with shape [1, 3, 224, 224]
        let image_t = Tensor::from_raw_buffer(
            self.img_buf.as_slice(),
            DType::U8,
            &[self.img_buf.rows(), self.img_buf.cols(), 3],
            self.pipeline.device(),
        )?
        .to_dtype(self.dtype)?
        .permute((2, 0, 1))?
        .affine(2. / 255., -1.)?
        .unsqueeze(0)?;

        let response = self
            .pipeline
            .run(&image_t, prompt, sample_len, stdout_debug)?;

        Ok(response)
    }

    /// Loads the PaliGemma model weights and tokenizer from the Hugging Face Hub.
    fn load_model(dtype: DType, device: &Device) -> Result<(Model, Tokenizer), PaligemmaError> {
        let client = HubClient::new()?;
        // TODO: add a way to load the model from a local path
        let repo_id = "google/paligemma-3b-mix-224";
        let revision = "main";

        let tokenizer_filename = client.download_file(repo_id, "tokenizer.json", Some(revision))?;
        let filenames = hub_load_safetensors(
            &client,
            repo_id,
            Some(revision),
            "model.safetensors.index.json",
        )?;

        let tokenizer = tokenizers::from_file(tokenizer_filename)?;

        let config = Config::paligemma_3b_224();
        // SAFETY: the safetensors files live in the local HF hub cache and are memory-mapped
        // read-only. Soundness requires that no other process truncates or modifies them while
        // the model is loaded; the cache is not expected to be mutated concurrently.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&filenames, dtype, device)? };

        let model = Model::new(&config, vb)?;

        Ok((model, tokenizer))
    }
}
