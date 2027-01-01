//! Operations shared by the text decoder and the vision encoder.

use super::weights::{f32_from_bf16, Qwen35Weights, WeightsError};
use super::{Qwen35Error, TextConfig};

/// Error returned when loading or running decoder layers.
#[derive(Debug, thiserror::Error)]
pub(crate) enum DecoderError {
    #[error("cannot load decoder weights")]
    Weights(#[from] WeightsError),
    #[error(transparent)]
    Config(#[from] Qwen35Error),
    #[error("invalid decoder input: {0}")]
    InvalidInput(String),
    #[error("{current} cached and {added} new tokens exceed the context length {max}")]
    ContextLengthExceeded {
        current: usize,
        added: usize,
        max: usize,
    },
}

impl From<DecoderError> for Qwen35Error {
    /// Keeps the variants that the public error has too, with their sources.
    fn from(err: DecoderError) -> Self {
        match err {
            DecoderError::Config(err) => err,
            DecoderError::Weights(WeightsError::Hub(err)) => Self::Hub(err),
            DecoderError::Weights(WeightsError::Io { path, source }) => Self::Io { path, source },
            DecoderError::Weights(WeightsError::Json(err)) => Self::Json(err),
            DecoderError::Weights(err) => Self::Weights(Box::new(err)),
            DecoderError::InvalidInput(reason) => Self::InvalidInput(reason),
            // The public variant for the context length promises that no layer has run yet.
            err => Self::InvalidInput(err.to_string()),
        }
    }
}

/// Checks the length of the slice called `what`.
pub(super) fn check_len(what: &str, got: usize, expected: usize) -> Result<(), DecoderError> {
    if got == expected {
        return Ok(());
    }
    Err(DecoderError::InvalidInput(format!(
        "{what} has length {got}, expected {expected}"
    )))
}

/// Returns a [`DecoderError::InvalidInput`] that describes the problem as `reason`.
pub(super) fn invalid_input(reason: &str) -> DecoderError {
    DecoderError::InvalidInput(reason.to_string())
}

/// Vector of `len` zeros, or [`Qwen35Error::InvalidConfig`] where `vec!` would abort.
pub(super) fn try_zeros(what: &str, len: usize) -> Result<Vec<f32>, Qwen35Error> {
    let mut buffer = Vec::new();
    let failed = |_| Qwen35Error::InvalidConfig(format!("no room for {len} {what}"));
    buffer.try_reserve_exact(len).map_err(failed)?;
    buffer.resize(len, 0.0);
    Ok(buffer)
}

/// Row-major matrix that stays in bf16, half the size of `f32`.
#[derive(Debug)]
pub(crate) struct Bf16Matrix {
    rows: usize,
    cols: usize,
    data: Vec<u16>,
}

impl Bf16Matrix {
    /// Loads a nonempty `BF16` tensor of shape `[rows, cols]`.
    pub(crate) fn load(
        weights: &Qwen35Weights,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, DecoderError> {
        Self::load_flat(weights, name, rows, &[cols])
    }

    /// Loads a nonempty `BF16` tensor of shape `[rows, inner..]` and flattens `inner` to columns.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `rows` or an element of `inner` is zero, and
    /// [`DecoderError::Weights`] if the tensor is missing, cannot be read or has another shape or
    /// dtype. The buffer uses `vec!`, which aborts if it cannot be allocated.
    pub(crate) fn load_flat(
        weights: &Qwen35Weights,
        name: &str,
        rows: usize,
        inner: &[usize],
    ) -> Result<Self, DecoderError> {
        let shape = [&[rows], inner].concat();
        if shape.contains(&0) {
            let reason = format!("`{name}` has an empty shape {shape:?}");
            return Err(Qwen35Error::InvalidConfig(reason).into());
        }
        // The checkpoint has this shape, so the products cannot overflow.
        weights.require_shape(name, &shape)?;
        let cols = inner.iter().product();
        let mut data = vec![0; rows * cols];
        weights.read_bf16_into(name, &mut data)?;
        Ok(Self { rows, cols, data })
    }

    /// Number of rows, the length of the output of [`matvec`](Self::matvec).
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns, the length of the input of [`matvec`](Self::matvec).
    pub(super) fn cols(&self) -> usize {
        self.cols
    }

    /// Writes row `row`, which must exist, to `out`.
    pub(crate) fn read_row(&self, row: usize, out: &mut [f32]) -> Result<(), DecoderError> {
        check_len("matrix row", out.len(), self.cols)?;
        let row = self.data.chunks_exact(self.cols).nth(row);
        let row = row.ok_or_else(|| DecoderError::InvalidInput("no such matrix row".into()))?;
        for (out, &w) in out.iter_mut().zip(row) {
            *out = f32_from_bf16(w);
        }
        Ok(())
    }

    /// Writes the product of the matrix and `x` to `out`.
    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), DecoderError> {
        check_len("matrix input", x.len(), self.cols)?;
        check_len("matrix output", out.len(), self.rows)?;
        for (out, row) in out.iter_mut().zip(self.data.chunks_exact(self.cols)) {
            let products = row.iter().zip(x).map(|(&w, x)| f32_from_bf16(w) * x);
            *out = products.sum();
        }
        Ok(())
    }
}

/// Loads a nonempty `BF16` or `F32` tensor of shape `[len]`.
///
/// # Errors
///
/// Returns [`Qwen35Error::InvalidConfig`] if `len` is zero, and [`DecoderError::Weights`] if the
/// tensor is missing, cannot be read or has another shape or dtype. The buffer uses `vec!`, which
/// aborts if it cannot be allocated.
pub(crate) fn load_f32_1d(
    weights: &Qwen35Weights,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, DecoderError> {
    if len == 0 {
        let reason = format!("`{name}` has an empty shape [0]");
        return Err(Qwen35Error::InvalidConfig(reason).into());
    }
    weights.require_shape(name, &[len])?;
    let mut data = vec![0.0; len];
    weights.read_f32_into(name, &mut data)?;
    Ok(data)
}

/// Writes `(1 + weight) * x / sqrt(mean(x^2) + eps)` to `out`; the slices must not be empty.
pub(crate) fn rms_norm_zero_centered(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), DecoderError> {
    if weight.is_empty() {
        return Err(invalid_input("norm of an empty slice"));
    }
    check_len("norm input", x.len(), weight.len())?;
    check_len("norm output", out.len(), weight.len())?;
    let mean = x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
        *out = (1.0 + w) * (x * scale);
    }
    Ok(())
}

/// Adds `x` to `out`, element by element.
pub(crate) fn add_assign(out: &mut [f32], x: &[f32]) -> Result<(), DecoderError> {
    check_len("added slice", x.len(), out.len())?;
    for (out, x) in out.iter_mut().zip(x) {
        *out += x;
    }
    Ok(())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Gated MLP of a decoder layer.
#[derive(Debug)]
pub(crate) struct MlpWeights {
    gate_proj: Bf16Matrix,
    up_proj: Bf16Matrix,
    down_proj: Bf16Matrix,
}

impl MlpWeights {
    /// Loads the three projections of the layer whose tensor names start with `prefix`.
    pub(crate) fn load(
        weights: &Qwen35Weights,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self, DecoderError> {
        let load = |name: &str, rows, cols| {
            Bf16Matrix::load(weights, &format!("{prefix}mlp.{name}.weight"), rows, cols)
        };
        Ok(Self {
            gate_proj: load("gate_proj", intermediate, hidden)?,
            up_proj: load("up_proj", intermediate, hidden)?,
            down_proj: load("down_proj", hidden, intermediate)?,
        })
    }

    /// Writes `down(silu(gate(x)) * up(x))` to `scratch.out`, where `x` is `scratch.normed`.
    pub(crate) fn forward(&self, scratch: &mut MlpScratch) -> Result<(), DecoderError> {
        let MlpScratch {
            normed,
            gate,
            up,
            out,
        } = scratch;
        self.gate_proj.matvec(normed, gate)?;
        self.up_proj.matvec(normed, up)?;
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate = silu(*gate) * *up;
        }
        self.down_proj.matvec(gate, out)
    }
}

/// Buffers for one token in an MLP, reused across tokens and layers of the same sizes.
#[derive(Debug)]
pub(crate) struct MlpScratch {
    /// Normalized input, written by the caller.
    pub(crate) normed: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// Output of the last [`MlpWeights::forward`].
    pub(crate) out: Vec<f32>,
}

impl MlpScratch {
    /// Allocates the buffers to run `mlp`.
    pub(crate) fn new(mlp: &MlpWeights) -> Self {
        let (hidden, intermediate) = (mlp.down_proj.rows, mlp.down_proj.cols);
        Self {
            normed: vec![0.0; hidden],
            gate: vec![0.0; intermediate],
            up: vec![0.0; intermediate],
            out: vec![0.0; hidden],
        }
    }
}

/// Rotary embedding of the leading dimensions of a head by a temporal, height, width position.
#[derive(Debug)]
pub(crate) struct TextRope {
    head_dim: usize,
    /// Position axis and inverse frequency of each rotated pair.
    pairs: Vec<(usize, f32)>,
}

impl TextRope {
    /// Precomputes the frequencies.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::Config`] if `RopeParameters::rotated_pairs` rejects the parameters.
    pub(crate) fn new(cfg: &TextConfig) -> Result<Self, DecoderError> {
        let rope = &cfg.rope_parameters;
        let count = rope.rotated_pairs(cfg.head_dim)?;
        let [_, height, width] = rope.mrope_section;
        let pair = |i: usize| {
            let axis = match i % 3 {
                1 if i < 3 * height => 1,
                2 if i < 3 * width => 2,
                _ => 0,
            };
            (axis, rope.inverse_frequency(i, count))
        };
        Ok(Self {
            head_dim: cfg.head_dim,
            pairs: (0..count).map(pair).collect(),
        })
    }

    /// Dimensions of the heads that [`apply_3d`](Self::apply_3d) rotates.
    pub(crate) fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Rotates `head` in place by a position; dimensions past the rotated ones do not change.
    pub(crate) fn apply_3d(
        &self,
        pos_thw: [usize; 3],
        head: &mut [f32],
    ) -> Result<(), DecoderError> {
        check_len("rotated head", head.len(), self.head_dim)?;
        let (first, second) = head.split_at_mut(self.pairs.len());
        for ((a, b), &(axis, inv_freq)) in first.iter_mut().zip(second).zip(&self.pairs) {
            let (sin, cos) = (pos_thw[axis] as f32 * inv_freq).sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
        Ok(())
    }
}
