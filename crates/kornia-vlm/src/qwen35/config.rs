use std::path::Path;

use serde::Deserialize;

use super::{io_error, Qwen35Error};
use crate::hub::HubClient;

const MODEL_TYPE: &str = "qwen3_5";
/// Largest accepted `head_dim`, far above the published 256: a damaged value must not cause a huge
/// allocation.
const MAX_HEAD_DIM: usize = 1 << 16;

/// Token mixer of a text layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LayerType {
    /// Gated linear attention with a convolution and a recurrent state.
    LinearAttention,
    /// Gated softmax attention with a key/value cache.
    FullAttention,
}

/// Rotary position embedding of the full attention layers.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct RopeParameters {
    /// Base of the inverse frequencies: positive and finite as `f32`, and not so small that the
    /// angle of some position would overflow.
    pub rope_theta: f64,
    /// Fraction of `head_dim` that is rotated, in `(0, 1]`.
    pub partial_rotary_factor: f64,
    /// Rotated frequency pairs for the temporal, height and width positions.
    ///
    /// Height and width take every third frequency, from the second and the third one, and
    /// temporal takes the rest. [`Qwen35Config::validate`] checks that the sections sum to the
    /// `pairs` rotated in a head, and that height and width fit their slots: at most
    /// `(pairs + 1) / 3` and `pairs / 3`, rounded down.
    pub mrope_section: [usize; 3],
    /// Whether the three sections alternate along the frequencies.
    ///
    /// Must be `true`: [`Qwen35Config::validate`] rejects `false` as unsupported.
    pub mrope_interleaved: bool,
    rope_type: String,
}

impl RopeParameters {
    /// Checks the parameters for heads of `head_dim` dimensions and counts the rotated pairs.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if
    ///
    /// - `rope_type` is not `default` or `mrope_interleaved` is `false`,
    /// - `head_dim` is larger than 65536,
    /// - `partial_rotary_factor` is outside `(0, 1]` or rotates less than one pair,
    /// - `mrope_section` does not sum to the pairs, or its height or width exceeds its slots,
    /// - `rope_theta` is not positive and finite as `f32`, or so small that an angle overflows.
    pub(super) fn rotated_pairs(&self, head_dim: usize) -> Result<usize, Qwen35Error> {
        check_supported("rope_type", &self.rope_type, &["default"])?;
        let factor = self.partial_rotary_factor;
        let rotated = (factor * head_dim as f64) as usize;
        let pairs = rotated / 2;
        // A f64 sum, so that absurd section sizes cannot overflow.
        let covered: f64 = self.mrope_section.iter().map(|&s| s as f64).sum();
        let [_, height, width] = self.mrope_section;
        let theta = self.rope_theta as f32;
        let invalid = |reason: &str| Err(Qwen35Error::InvalidConfig(reason.to_string()));
        if !self.mrope_interleaved {
            return invalid("mrope_interleaved = false is not supported");
        }
        if head_dim > MAX_HEAD_DIM {
            return invalid(&format!("head_dim must be at most {MAX_HEAD_DIM}"));
        }
        if !(factor > 0.0 && factor <= 1.0) {
            return invalid("partial_rotary_factor must be in (0, 1]");
        }
        if pairs == 0 {
            return invalid("partial_rotary_factor * head_dim must rotate at least one pair");
        }
        if covered * 2.0 != rotated as f64 {
            return invalid("mrope_section must cover partial_rotary_factor * head_dim");
        }
        if height > (pairs + 1) / 3 || width > pairs / 3 {
            return invalid("mrope_section height or width exceeds its interleaved slots");
        }
        if !(theta.is_finite() && theta > 0.0) {
            return invalid("rope_theta must be positive and finite as f32");
        }
        // Below a base of 1 the last frequency is the largest one, otherwise none exceeds 1.
        let largest = self.inverse_frequency(pairs - 1, pairs);
        if !(usize::MAX as f32 * largest).is_finite() {
            return invalid("rope_theta is too small for finite angles");
        }
        Ok(pairs)
    }

    /// Inverse frequency of rotated pair `i` of `pairs`.
    ///
    /// Every step rounds to `f32`: one rounding from `f64` would give other frequencies, and so
    /// visibly other angles at large positions.
    pub(super) fn inverse_frequency(&self, i: usize, pairs: usize) -> f32 {
        1.0 / (self.rope_theta as f32).powf(i as f32 / pairs as f32)
    }
}

/// Text decoder dimensions.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct TextConfig {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the MLP.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Token mixer of each layer.
    pub layer_types: Vec<LayerType>,
    /// Query heads of a full attention layer.
    pub num_attention_heads: usize,
    /// Key/value heads of a full attention layer.
    pub num_key_value_heads: usize,
    /// Width of a full attention head, at most 65536; `hidden_size` does not determine it.
    pub head_dim: usize,
    /// Window of the causal convolution in a linear attention layer.
    pub linear_conv_kernel_dim: usize,
    /// Query/key heads of a linear attention layer.
    pub linear_num_key_heads: usize,
    /// Width of a linear attention query/key head.
    pub linear_key_head_dim: usize,
    /// Value heads of a linear attention layer.
    pub linear_num_value_heads: usize,
    /// Width of a linear attention value head.
    pub linear_value_head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Longest supported sequence, in tokens.
    pub max_position_embeddings: usize,
    /// Epsilon of the RMS normalizations, positive and finite as `f32`.
    pub rms_norm_eps: f64,
    /// Id of the end-of-text token; chat turns end with a different token.
    pub eos_token_id: u32,
    /// Rotary position embedding.
    pub rope_parameters: RopeParameters,
    model_type: String,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
}

/// Vision encoder dimensions.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct VisionConfig {
    /// Number of encoder layers.
    pub depth: usize,
    /// Width of the encoder.
    pub hidden_size: usize,
    /// Width of the MLP.
    pub intermediate_size: usize,
    /// Attention heads.
    pub num_heads: usize,
    /// Channels of the input image.
    pub in_channels: usize,
    /// Side of a square patch, in pixels.
    pub patch_size: usize,
    /// Frames merged into one patch.
    pub temporal_patch_size: usize,
    /// Side of the square of patches merged into one text token.
    pub spatial_merge_size: usize,
    /// Learned position embeddings, laid out as a square grid.
    pub num_position_embeddings: usize,
    /// Width of the projected output, equal to the text `hidden_size`.
    pub out_hidden_size: usize,
    model_type: String,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

/// Contents of the `config.json` of a dense Qwen3.5 checkpoint.
///
/// Call [`validate`](Self::validate) after deserializing directly or changing a field.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct Qwen35Config {
    /// Text decoder.
    pub text_config: TextConfig,
    /// Vision encoder.
    pub vision_config: VisionConfig,
    /// Placeholder token replaced by image features.
    pub image_token_id: u32,
    /// Placeholder token replaced by video features.
    pub video_token_id: u32,
    /// Token before image or video placeholders.
    pub vision_start_token_id: u32,
    /// Token after image or video placeholders.
    pub vision_end_token_id: u32,
    /// Whether the output projection reuses the token embeddings; `false` when absent.
    ///
    /// Only the top-level value counts: a copy inside `text_config` is ignored.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    model_type: String,
}

/// The one field read before the rest, as other model types have other fields.
#[derive(Deserialize)]
struct Header {
    model_type: String,
}

/// Checks that `value` is one of the `supported` values of `field`.
fn check_supported(field: &str, value: &str, supported: &[&str]) -> Result<(), Qwen35Error> {
    if supported.contains(&value) {
        return Ok(());
    }
    Err(Qwen35Error::InvalidConfig(format!(
        "unsupported {field} {value:?}, expected {}",
        supported.join(" or ")
    )))
}

impl Qwen35Config {
    /// Parses and validates a `config.json` document.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] for another model type, such as a mixture of
    /// experts, [`Qwen35Error::Json`] on a missing or mistyped field, or an error of
    /// [`validate`](Self::validate).
    pub fn from_json_str(json: &str) -> Result<Self, Qwen35Error> {
        let header: Header = serde_json::from_str(json)?;
        check_supported("model_type", &header.model_type, &[MODEL_TYPE])?;
        let config: Self = serde_json::from_str(json)?;
        config.validate()?;
        Ok(config)
    }

    /// Reads a `config.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Io`] if the file cannot be read, or an error of
    /// [`from_json_str`](Self::from_json_str).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Qwen35Error> {
        let path = path.as_ref();
        Self::from_json_str(&std::fs::read_to_string(path).map_err(io_error(path))?)
    }

    /// Loads the configuration of a Hub repository, from the local cache when present.
    ///
    /// `revision` is a branch, tag or commit; `None` is the default branch.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Hub`] if the file cannot be resolved, or an error of
    /// [`from_file`](Self::from_file).
    pub fn from_hub(repo_id: &str, revision: Option<&str>) -> Result<Self, Qwen35Error> {
        Self::from_file(HubClient::new()?.download_file(repo_id, "config.json", revision)?)
    }

    /// Checks that the values are supported, in range and consistent with each other.
    ///
    /// Fields that this type does not know are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] naming the first violated invariant.
    pub fn validate(&self) -> Result<(), Qwen35Error> {
        let (t, v) = (&self.text_config, &self.vision_config);
        let rope = &t.rope_parameters;
        // Published files name the vision model type like the whole model; newer ones may not.
        #[rustfmt::skip]
        let supported: [(&str, &str, &[&str]); 5] = [
            ("model_type", &self.model_type, &[MODEL_TYPE]),
            ("text model_type", &t.model_type, &["qwen3_5_text"]),
            ("vision model_type", &v.model_type, &[MODEL_TYPE, "qwen3_5_vision"]),
            ("text hidden_act", &t.hidden_act, &["silu"]),
            ("vision hidden_act", &v.hidden_act, &["gelu_pytorch_tanh"]),
        ];
        for (field, value, values) in supported {
            check_supported(field, value, values)?;
        }
        #[rustfmt::skip]
        let dims = [
            t.hidden_size, t.intermediate_size, t.num_hidden_layers, t.num_attention_heads,
            t.num_key_value_heads, t.head_dim, t.linear_conv_kernel_dim, t.linear_num_key_heads,
            t.linear_key_head_dim, t.linear_num_value_heads, t.linear_value_head_dim, t.vocab_size,
            t.max_position_embeddings, v.depth, v.hidden_size, v.intermediate_size, v.num_heads,
            v.in_channels, v.patch_size, v.temporal_patch_size, v.spatial_merge_size,
            v.num_position_embeddings, v.out_hidden_size,
        ];
        let eps = t.rms_norm_eps as f32;
        let token_ids = [
            t.eos_token_id,
            self.image_token_id,
            self.video_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
        ];
        let grid_side = v.num_position_embeddings.isqrt();
        #[rustfmt::skip]
        let checks = [
            (!t.attention_bias, "attention_bias is not supported"),
            (v.deepstack_visual_indexes.is_empty(), "deepstack_visual_indexes is not supported"),
            (!dims.contains(&0), "every dimension must be nonzero"),
            (t.layer_types.len() == t.num_hidden_layers, "layer_types needs num_hidden_layers entries"),
            (t.num_attention_heads.is_multiple_of(t.num_key_value_heads),
                "num_attention_heads must be a multiple of num_key_value_heads"),
            (t.linear_num_value_heads.is_multiple_of(t.linear_num_key_heads),
                "linear_num_value_heads must be a multiple of linear_num_key_heads"),
            (eps.is_finite() && eps > 0.0, "rms_norm_eps must be positive and finite as f32"),
            (token_ids.iter().all(|&id| (id as usize) < t.vocab_size),
                "every token id must be less than vocab_size"),
            (v.hidden_size.is_multiple_of(v.num_heads),
                "vision hidden_size must be a multiple of num_heads"),
            (grid_side * grid_side == v.num_position_embeddings,
                "num_position_embeddings must be a square"),
            (v.out_hidden_size == t.hidden_size, "vision out_hidden_size must equal text hidden_size"),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, reason)) => Err(Qwen35Error::InvalidConfig(reason.to_string())),
            None => rope.rotated_pairs(t.head_dim).map(drop),
        }
    }
}
