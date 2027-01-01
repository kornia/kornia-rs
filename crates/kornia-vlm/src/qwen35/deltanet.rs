//! Gated linear attention decoder layer and its recurrent state.
//!
//! The attention follows the gated delta rule (arXiv:2412.06464), one token at a time: its cost and
//! its state do not grow with the number of past tokens.

use super::ops::{add_assign, check_len, load_f32_1d, rms_norm_zero_centered, sigmoid, silu};
use super::ops::{Bf16Matrix, DecoderError, MlpScratch, MlpWeights};
use super::weights::Qwen35Weights;
use super::{LayerType, Qwen35Error, TextConfig};

/// Epsilon of the query and key normalization, which does not depend on the configuration.
const QUERY_KEY_EPS: f32 = 1e-6;

/// Sizes that a layer shares with its state and scratch buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dims {
    hidden: usize,
    intermediate: usize,
    conv_kernel: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    num_v_heads: usize,
    head_v_dim: usize,
}

impl Dims {
    /// Checks the sizes of the attention: afterwards none of their products overflows.
    fn new(cfg: &TextConfig) -> Result<Self, Qwen35Error> {
        let dims = Self {
            hidden: cfg.hidden_size,
            intermediate: cfg.intermediate_size,
            conv_kernel: cfg.linear_conv_kernel_dim,
            num_k_heads: cfg.linear_num_key_heads,
            head_k_dim: cfg.linear_key_head_dim,
            num_v_heads: cfg.linear_num_value_heads,
            head_v_dim: cfg.linear_value_head_dim,
        };
        let check = || {
            let key = dims.num_k_heads.checked_mul(dims.head_k_dim)?;
            let value = dims.num_v_heads.checked_mul(dims.head_v_dim)?;
            let conv = key.checked_mul(2)?.checked_add(value)?;
            let conv_weight = conv.checked_mul(dims.conv_kernel)?;
            let recurrent = value.checked_mul(dims.head_k_dim)?;
            // This also rejects zero key heads, as no other number is a multiple of zero.
            let grouped = dims.num_v_heads.is_multiple_of(dims.num_k_heads);
            (conv_weight > 0 && recurrent > 0 && grouped).then_some(dims)
        };
        check().ok_or_else(|| {
            Qwen35Error::InvalidConfig(format!("invalid linear attention sizes: {dims:?}"))
        })
    }

    /// Size of all queries, or of all keys.
    fn key_dim(&self) -> usize {
        self.num_k_heads * self.head_k_dim
    }

    fn value_dim(&self) -> usize {
        self.num_v_heads * self.head_v_dim
    }

    /// Channels of the convolution: all queries, keys and values.
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// What one layer remembers of the past tokens, in buffers that never grow.
#[derive(Debug)]
pub(crate) struct DeltaNetState {
    dims: Dims,
    /// Last `conv_kernel - 1` inputs of each convolution channel, oldest first.
    pub(super) conv_state: Vec<f32>,
    /// Associates keys with values, laid out as `[value head, head_k_dim, head_v_dim]`.
    pub(super) recurrent_state: Vec<f32>,
}

impl DeltaNetState {
    /// Allocates the state before the first token, which is zero.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if a linear attention size is zero, the value heads
    /// are not a multiple of the key heads, a size overflows or a buffer cannot be allocated.
    pub(crate) fn try_new(cfg: &TextConfig) -> Result<Self, DecoderError> {
        let dims = Dims::new(cfg)?;
        let conv_len = dims.conv_dim() * (dims.conv_kernel - 1);
        let recurrent_len = dims.value_dim() * dims.head_k_dim;
        // `vec!` would abort if the allocation fails. Nothing is written before both succeed.
        let (mut conv, mut recurrent) = (Vec::new(), Vec::new());
        let failed = |_| Qwen35Error::InvalidConfig(format!("cannot allocate state for {dims:?}"));
        conv.try_reserve_exact(conv_len).map_err(failed)?;
        recurrent.try_reserve_exact(recurrent_len).map_err(failed)?;
        conv.resize(conv_len, 0.0);
        recurrent.resize(recurrent_len, 0.0);
        Ok(Self {
            dims,
            conv_state: conv,
            recurrent_state: recurrent,
        })
    }

    /// Forgets the past tokens and keeps the buffers.
    pub(crate) fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.recurrent_state.fill(0.0);
    }
}

/// Buffers for one token, reused across tokens and layers of the same sizes.
#[derive(Debug)]
pub(crate) struct DeltaNetScratch {
    dims: Dims,
    heads: HeadBuffers,
    mlp: MlpScratch,
}

#[derive(Debug)]
struct HeadBuffers {
    /// Queries, keys and values of all heads, in this order.
    qkv: Vec<f32>,
    gate: Vec<f32>,
    /// Update rate of each value head, before the sigmoid.
    rate: Vec<f32>,
    /// Decay input of each value head.
    decay: Vec<f32>,
    /// Change of the value that one head associates with the current key.
    delta: Vec<f32>,
    output: Vec<f32>,
}

impl DeltaNetScratch {
    /// Allocates the buffers to run `layer`.
    pub(crate) fn new(layer: &GatedDeltaNetLayer) -> Self {
        let dims = layer.dims;
        Self {
            dims,
            heads: HeadBuffers {
                qkv: vec![0.0; dims.conv_dim()],
                gate: vec![0.0; dims.value_dim()],
                rate: vec![0.0; dims.num_v_heads],
                decay: vec![0.0; dims.num_v_heads],
                delta: vec![0.0; dims.head_v_dim],
                output: vec![0.0; dims.value_dim()],
            },
            mlp: MlpScratch::new(&layer.mlp),
        }
    }
}

/// Decoder layer with gated linear attention, where each key head serves a group of value heads.
#[derive(Debug)]
pub(crate) struct GatedDeltaNetLayer {
    dims: Dims,
    eps: f32,
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    in_proj_qkv: Bf16Matrix,
    in_proj_z: Bf16Matrix,
    in_proj_b: Bf16Matrix,
    in_proj_a: Bf16Matrix,
    /// Laid out as `[channel, conv_kernel]`; the last weight of a channel is for the current token.
    conv1d: Vec<f32>,
    pub(super) a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    pub(super) norm: Vec<f32>,
    out_proj: Bf16Matrix,
    mlp: MlpWeights,
}

impl GatedDeltaNetLayer {
    /// Loads layer `layer_idx`, whose tensors must have the shapes that `cfg` implies. The
    /// activation is always SiLU; only `Qwen35Config::validate` rejects a `cfg` with another one.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `cfg` has no such linear attention layer, a zero
    /// size, impossible head sizes or an `rms_norm_eps` that is not positive and finite as `f32`,
    /// and [`DecoderError::Weights`] for a tensor that is missing, has another shape or dtype, or
    /// cannot be read.
    pub(crate) fn from_weights(
        cfg: &TextConfig,
        layer_idx: usize,
        weights: &Qwen35Weights,
    ) -> Result<Self, DecoderError> {
        if cfg.layer_types.get(layer_idx) != Some(&LayerType::LinearAttention) {
            let reason = format!("layer {layer_idx} is not linear attention");
            return Err(Qwen35Error::InvalidConfig(reason).into());
        }
        let eps = cfg.rms_norm_eps as f32;
        if !(eps.is_finite() && eps > 0.0) {
            let reason = "rms_norm_eps must be positive and finite as f32";
            return Err(Qwen35Error::InvalidConfig(reason.to_string()).into());
        }
        let dims = Dims::new(cfg)?;
        let (hidden, num_v_heads) = (dims.hidden, dims.num_v_heads);
        let (conv_dim, value_dim) = (dims.conv_dim(), dims.value_dim());

        let prefix = format!("model.language_model.layers.{layer_idx}.");
        let vector = |name: &str, len| load_f32_1d(weights, &format!("{prefix}{name}"), len);
        let matrix = |name: &str, rows, cols| {
            let name = format!("{prefix}linear_attn.{name}.weight");
            Bf16Matrix::load(weights, &name, rows, cols)
        };
        let conv_name = format!("{prefix}linear_attn.conv1d.weight");
        weights.require_shape(&conv_name, &[conv_dim, 1, dims.conv_kernel])?;
        let mut conv1d = vec![0.0; conv_dim * dims.conv_kernel];
        weights.read_f32_into(&conv_name, &mut conv1d)?;
        Ok(Self {
            dims,
            eps,
            input_layernorm: vector("input_layernorm.weight", hidden)?,
            post_attention_layernorm: vector("post_attention_layernorm.weight", hidden)?,
            in_proj_qkv: matrix("in_proj_qkv", conv_dim, hidden)?,
            in_proj_z: matrix("in_proj_z", value_dim, hidden)?,
            in_proj_b: matrix("in_proj_b", num_v_heads, hidden)?,
            in_proj_a: matrix("in_proj_a", num_v_heads, hidden)?,
            conv1d,
            a_log: vector("linear_attn.A_log", num_v_heads)?,
            dt_bias: vector("linear_attn.dt_bias", num_v_heads)?,
            norm: vector("linear_attn.norm.weight", dims.head_v_dim)?,
            out_proj: matrix("out_proj", hidden, value_dim)?,
            mlp: MlpWeights::load(weights, &prefix, hidden, dims.intermediate)?,
        })
    }

    /// Runs the layer on `[token, hidden]` states and writes states of the same shape to `out`.
    ///
    /// The tokens follow those that `state` has seen. The layer uses no positions. Non-finite input
    /// spoils `state` until [`DeltaNetState::reset`].
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidInput`] if the arguments do not match the layer or each
    /// other, and leaves `state` and `out` as they were.
    pub(crate) fn forward(
        &self,
        hidden: &[f32],
        state: &mut DeltaNetState,
        scratch: &mut DeltaNetScratch,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        self.check_inputs(hidden, state, scratch, out)?;
        let DeltaNetScratch { heads, mlp, .. } = scratch;
        let size = self.dims.hidden;
        for (x, out) in hidden.chunks_exact(size).zip(out.chunks_exact_mut(size)) {
            rms_norm_zero_centered(x, &self.input_layernorm, self.eps, &mut mlp.normed)?;
            self.attend(&mlp.normed, state, heads, out)?;
            add_assign(out, x)?;
            let norm = &self.post_attention_layernorm;
            rms_norm_zero_centered(out, norm, self.eps, &mut mlp.normed)?;
            self.mlp.forward(mlp)?;
            add_assign(out, &mlp.out)?;
        }
        Ok(())
    }

    /// Runs only the attention, on normalized states; otherwise like [`forward`](Self::forward).
    #[cfg(test)]
    pub(crate) fn forward_linear_attn(
        &self,
        hidden: &[f32],
        state: &mut DeltaNetState,
        scratch: &mut DeltaNetScratch,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        self.check_inputs(hidden, state, scratch, out)?;
        let size = self.dims.hidden;
        for (x, out) in hidden.chunks_exact(size).zip(out.chunks_exact_mut(size)) {
            self.attend(x, state, &mut scratch.heads, out)?;
        }
        Ok(())
    }

    /// Checks everything that could fail later, so that an error leaves the state unchanged.
    fn check_inputs(
        &self,
        hidden: &[f32],
        state: &DeltaNetState,
        scratch: &DeltaNetScratch,
        out: &[f32],
    ) -> Result<(), DecoderError> {
        check_len("layer output", out.len(), hidden.len())?;
        let reason = if hidden.is_empty() || !hidden.len().is_multiple_of(self.dims.hidden) {
            "hidden states must be whole tokens"
        } else if state.dims != self.dims {
            "state is for a layer of other sizes"
        } else if scratch.dims != self.dims {
            "scratch buffers are for a layer of other sizes"
        } else {
            return Ok(());
        };
        Err(DecoderError::InvalidInput(reason.to_string()))
    }

    /// Updates the state with one normalized token and writes what its queries read from it.
    fn attend(
        &self,
        x: &[f32],
        state: &mut DeltaNetState,
        buf: &mut HeadBuffers,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        let (k_dim, v_dim) = (self.dims.head_k_dim, self.dims.head_v_dim);
        self.in_proj_qkv.matvec(x, &mut buf.qkv)?;
        self.in_proj_z.matvec(x, &mut buf.gate)?;
        self.in_proj_b.matvec(x, &mut buf.rate)?;
        self.in_proj_a.matvec(x, &mut buf.decay)?;
        self.convolve(&mut state.conv_state, &mut buf.qkv);

        let (queries, keys_values) = buf.qkv.split_at_mut(self.dims.key_dim());
        let (keys, values) = keys_values.split_at_mut(self.dims.key_dim());
        normalize_heads(queries, k_dim, 1.0 / (k_dim as f32).sqrt());
        normalize_heads(keys, k_dim, 1.0);

        let v_heads_per_k_head = self.dims.num_v_heads / self.dims.num_k_heads;
        let associations = state.recurrent_state.chunks_exact_mut(k_dim * v_dim);
        let heads = associations
            .zip(values.chunks_exact(v_dim))
            .zip(buf.gate.chunks_exact(v_dim))
            .zip(buf.output.chunks_exact_mut(v_dim));
        for (head, (((association, value), gate), output)) in heads.enumerate() {
            let start = head / v_heads_per_k_head * k_dim;
            let (query, key) = (&queries[start..], &keys[start..]);
            let decay_input = buf.decay[head] + self.dt_bias[head];
            let decay = (-self.a_log[head].exp() * softplus(decay_input)).exp();
            let rate = sigmoid(buf.rate[head]);

            // Read the value that the decayed state associates with the key.
            buf.delta.fill(0.0);
            for (row, k) in association.chunks_exact_mut(v_dim).zip(key) {
                for (s, read) in row.iter_mut().zip(&mut buf.delta) {
                    *s *= decay;
                    *read += *s * k;
                }
            }
            for (delta, v) in buf.delta.iter_mut().zip(value) {
                *delta = (v - *delta) * rate;
            }
            // Move that value towards the new one; the query reads the updated state.
            output.fill(0.0);
            for ((row, k), q) in association.chunks_exact_mut(v_dim).zip(key).zip(query) {
                for ((s, delta), out) in row.iter_mut().zip(&buf.delta).zip(output.iter_mut()) {
                    *s += k * delta;
                    *out += *s * q;
                }
            }
            gated_rms_norm(output, &self.norm, gate, self.eps);
        }
        self.out_proj.matvec(&buf.output, out)
    }

    /// Replaces the new input of each channel by the activated convolution of the inputs up to it.
    fn convolve(&self, conv_state: &mut [f32], inputs: &mut [f32]) {
        let past = self.dims.conv_kernel - 1;
        let weights = self.conv1d.chunks_exact(past + 1);
        for (channel, (input, weights)) in inputs.iter_mut().zip(weights).enumerate() {
            let window = &mut conv_state[channel * past..(channel + 1) * past];
            let products = window.iter().zip(weights).map(|(x, w)| x * w);
            let sum = products.sum::<f32>() + *input * weights[past];
            // Overwrite the oldest input, then move it to the end. A kernel of 1 has no window.
            if let Some(oldest) = window.first_mut() {
                *oldest = *input;
                window.rotate_left(1);
            }
            *input = silu(sum);
        }
    }
}

/// Computes `ln(1 + exp(x))` without overflow.
pub(super) fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Replaces each head `x` by `x / sqrt(sum(x^2) + eps) * len`.
fn normalize_heads(heads: &mut [f32], head_dim: usize, len: f32) {
    for head in heads.chunks_exact_mut(head_dim) {
        let sum = head.iter().map(|x| x * x).sum::<f32>();
        let scale = 1.0 / (sum + QUERY_KEY_EPS).sqrt();
        head.iter_mut().for_each(|x| *x = *x * scale * len);
    }
}

/// Replaces `x` by `weight * silu(gate) * x / sqrt(mean(x^2) + eps)`, where the weight, unlike in
/// `rms_norm_zero_centered`, is not an offset from 1.
fn gated_rms_norm(x: &mut [f32], weight: &[f32], gate: &[f32], eps: f32) {
    let mean = x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((x, w), gate) in x.iter_mut().zip(weight).zip(gate) {
        *x = *x * scale * w * silu(*gate);
    }
}
