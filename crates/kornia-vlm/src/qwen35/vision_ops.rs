//! Normalization, activations, patch embedding and patch merger of the vision encoder.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

use super::ops::{add_assign, check_len, invalid_input, load_f32_1d, try_zeros};
use super::ops::{Bf16Matrix, DecoderError};
use super::weights::Qwen35Weights;
use super::{Qwen35Error, VisionConfig};

/// Epsilon of every layer normalization in the encoder; the configuration does not store it.
const LAYER_NORM_EPS: f64 = 1e-6;
/// Magnitude from which [`erfc`] switches from the power series to the continued fraction.
const ERFC_SPLIT: f64 = 2.0;
/// Terms of either expansion, enough for a relative error below 1e-9 at the split.
const ERFC_TERMS: u32 = 25;

/// Writes `(x - mean(x)) / sqrt(var(x) + 1e-6) * weight + bias` to `out`.
///
/// The variance is the mean squared deviation. A non-finite element of `x` makes all of `out` NaN.
/// The mean and the variance are computed in f64, as the small epsilon would amplify the rounding
/// error of an f32 mean where `x` is almost constant.
///
/// # Errors
///
/// Returns [`DecoderError::InvalidInput`] and leaves `out` unchanged if the slices are empty or
/// differ in length.
pub(crate) fn layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) -> Result<(), DecoderError> {
    if x.is_empty() {
        return Err(invalid_input("norm of an empty slice"));
    }
    check_len("norm weight", weight.len(), x.len())?;
    check_len("norm bias", bias.len(), x.len())?;
    check_len("norm output", out.len(), x.len())?;
    let len = x.len() as f64;
    let mean = x.iter().map(|&x| f64::from(x)).sum::<f64>() / len;
    let squared_deviation = |&x: &f32| {
        let d = f64::from(x) - mean;
        d * d
    };
    let var = x.iter().map(squared_deviation).sum::<f64>() / len;
    let scale = 1.0 / (var + LAYER_NORM_EPS).sqrt();
    for (((out, &x), w), b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
        let normed = ((f64::from(x) - mean) * scale) as f32;
        *out = normed * w + b;
    }
    Ok(())
}

/// Gaussian error linear unit with its `tanh` approximation, the activation of the block MLPs.
///
/// Negative infinity gives the limit 0, and NaN gives NaN.
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = (FRAC_2_SQRT_PI * FRAC_1_SQRT_2) as f32;
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

/// Exact Gaussian error linear unit `x / 2 * (1 + erf(x / sqrt(2)))`, the activation of the merger.
///
/// Computed with `1 + erf(x) = erfc(-x)`, as the sum would cancel for negative `x`. Negative
/// infinity gives the limit 0, and NaN gives NaN.
pub(crate) fn gelu_exact(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let x = f64::from(x);
    (0.5 * x * erfc(-x * FRAC_1_SQRT_2)) as f32
}

/// Complementary error function `1 - erf(x)`, precise relative to its value even where it is tiny.
///
/// Kept local so that the activations depend on neither a compute backend nor an external math crate.
pub(super) fn erfc(x: f64) -> f64 {
    let y = x.abs();
    let gauss = 0.5 * FRAC_2_SQRT_PI * (-y * y).exp();
    let terms = (1..=ERFC_TERMS).rev().map(f64::from);
    if y < ERFC_SPLIT {
        // 1 + y^2 / 1.5 * (1 + y^2 / 2.5 * (1 + ...))
        let series = terms.fold(1.0, |sum, k| 1.0 + sum * y * y / (k + 0.5));
        return 1.0 - 2.0 * x * gauss * series;
    }
    // y + 0.5 / (y + 1 / (y + 1.5 / (y + ...)))
    let fraction = terms.fold(y, |rest, k| y + 0.5 * k / rest);
    let tail = gauss / fraction;
    if x < 0.0 {
        2.0 - tail
    } else {
        tail
    }
}

/// Matrix product followed by a bias.
#[derive(Debug)]
pub(crate) struct Linear {
    weight: Bf16Matrix,
    bias: Vec<f32>,
}

impl Linear {
    /// Loads `{prefix}.weight` of shape `[rows, inner..]`, with `inner` flattened to columns, and
    /// `{prefix}.bias` with one element per row.
    ///
    /// The weight must be `BF16`; the bias can also be `F32`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `rows` or an element of `inner` is zero, and
    /// [`DecoderError::Weights`] for a tensor that is missing, cannot be read or has another shape
    /// or dtype.
    pub(crate) fn load(
        weights: &Qwen35Weights,
        prefix: &str,
        rows: usize,
        inner: &[usize],
    ) -> Result<Self, DecoderError> {
        Ok(Self {
            weight: Bf16Matrix::load_flat(weights, &format!("{prefix}.weight"), rows, inner)?,
            bias: load_f32_1d(weights, &format!("{prefix}.bias"), rows)?,
        })
    }

    /// Writes `weight * x + bias` to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidInput`] and leaves `out` unchanged unless `x` has one element
    /// per column of the weight and `out` one per row.
    pub(crate) fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<(), DecoderError> {
        self.weight.matvec(x, out)?;
        add_assign(out, &self.bias)
    }
}

/// Projection of the pixels of a patch to its embedding.
#[derive(Debug)]
pub(crate) struct VisionPatchEmbed(Linear);

impl VisionPatchEmbed {
    /// Loads the projection, stored as a convolution whose stride is its kernel size.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `cfg` gives the projection a zero size, and
    /// [`DecoderError::Weights`] for a tensor that is missing, cannot be read or has another shape
    /// or dtype.
    pub(crate) fn load(cfg: &VisionConfig, weights: &Qwen35Weights) -> Result<Self, DecoderError> {
        let patch = cfg.patch_size;
        let kernel = [cfg.in_channels, cfg.temporal_patch_size, patch, patch];
        let prefix = "model.visual.patch_embed.proj";
        Linear::load(weights, prefix, cfg.hidden_size, &kernel).map(Self)
    }

    /// Writes the embedding of each patch of `pixels` to `out`, of shape `[patch, hidden]`.
    ///
    /// `pixels` is `[patch, channel, frame, row, column]`. A non-finite pixel makes the embedding
    /// of its patch non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidInput`] and leaves `out` unchanged if `pixels` is not one or
    /// more whole patches, or `out` has another number of patches.
    pub(crate) fn forward(&self, pixels: &[f32], out: &mut [f32]) -> Result<(), DecoderError> {
        let (rows, cols) = (self.0.weight.rows(), self.0.weight.cols());
        if pixels.is_empty() || !pixels.len().is_multiple_of(cols) {
            return Err(invalid_input("pixels must be whole patches"));
        }
        let patches = pixels.len() / cols;
        check_len("patch embeddings", out.len(), patches.saturating_mul(rows))?;
        for (x, out) in pixels.chunks_exact(cols).zip(out.chunks_exact_mut(rows)) {
            self.0.forward(x, out)?;
        }
        Ok(())
    }
}

/// Projection of each square block of patches to one text token.
#[derive(Debug)]
pub(crate) struct VisionPatchMerger {
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
}

/// Buffers for one block, reused across blocks and calls.
#[derive(Debug)]
pub(crate) struct MergerScratch {
    normed: Vec<f32>,
    activated: Vec<f32>,
}

impl MergerScratch {
    /// Allocates the buffers to run `merger`, each as long as one block of its input.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if a buffer cannot be allocated.
    pub(crate) fn try_new(merger: &VisionPatchMerger) -> Result<Self, DecoderError> {
        let len = merger.fc1.weight.cols();
        Ok(Self {
            normed: try_zeros("merger buffer elements", len)?,
            activated: try_zeros("merger buffer elements", len)?,
        })
    }
}

impl VisionPatchMerger {
    /// Loads the normalization and the two projections.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `cfg` gives the merger a zero size or the size of
    /// a block overflows, and [`DecoderError::Weights`] for a tensor that is missing, cannot be
    /// read or has another shape or dtype.
    pub(crate) fn load(cfg: &VisionConfig, weights: &Qwen35Weights) -> Result<Self, DecoderError> {
        let (hidden, merge) = (cfg.hidden_size, cfg.spatial_merge_size);
        let block = merge.checked_mul(merge).and_then(|n| n.checked_mul(hidden));
        let block = block.ok_or_else(|| {
            Qwen35Error::InvalidConfig(format!(
                "hidden_size {hidden} with spatial_merge_size {merge} is too large"
            ))
        })?;
        let prefix = "model.visual.merger";
        let linear =
            |name, rows| Linear::load(weights, &format!("{prefix}.{name}"), rows, &[block]);
        Ok(Self {
            norm_weight: load_f32_1d(weights, &format!("{prefix}.norm.weight"), hidden)?,
            norm_bias: load_f32_1d(weights, &format!("{prefix}.norm.bias"), hidden)?,
            fc1: linear("linear_fc1", block)?,
            fc2: linear("linear_fc2", cfg.out_hidden_size)?,
        })
    }

    /// Writes one token per block of `hidden` to `out`, of shape `[block, out_hidden]`.
    ///
    /// `hidden` is `[patch, hidden]`, with the patches of a block next to each other; each patch
    /// is normalized on its own. A non-finite value makes the token of its block NaN.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidInput`] and leaves `scratch` and `out` unchanged if `hidden`
    /// is not one or more whole blocks, `out` has another number of tokens, or `scratch` is for a
    /// merger of another block size.
    pub(crate) fn forward(
        &self,
        hidden: &[f32],
        scratch: &mut MergerScratch,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        let (block, out_dim) = (self.fc1.weight.cols(), self.fc2.weight.rows());
        if hidden.is_empty() || !hidden.len().is_multiple_of(block) {
            return Err(invalid_input("hidden states must be whole blocks"));
        }
        let tokens = hidden.len() / block;
        check_len("merged tokens", out.len(), tokens.saturating_mul(out_dim))?;
        check_len("merger buffer", scratch.normed.len(), block)?;
        let MergerScratch { normed, activated } = scratch;
        let dim = self.norm_weight.len();
        for (block, out) in hidden
            .chunks_exact(block)
            .zip(out.chunks_exact_mut(out_dim))
        {
            for (x, normed) in block.chunks_exact(dim).zip(normed.chunks_exact_mut(dim)) {
                layer_norm(x, &self.norm_weight, &self.norm_bias, normed)?;
            }
            self.fc1.forward(normed, activated)?;
            for value in activated.iter_mut() {
                *value = gelu_exact(*value);
            }
            self.fc2.forward(activated, out)?;
        }
        Ok(())
    }
}
