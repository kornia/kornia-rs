//! Gated full attention decoder layer and its key/value cache.

use super::ops::{add_assign, check_len, load_f32_1d, rms_norm_zero_centered, sigmoid};
use super::ops::{try_zeros, Bf16Matrix, DecoderError, MlpScratch, MlpWeights, TextRope};
use super::weights::Qwen35Weights;
use super::{LayerType, Qwen35Error, TextConfig};

/// Rotated keys and values of the past tokens of one layer, in buffers that never grow.
#[derive(Debug)]
pub(crate) struct KvCache {
    /// Laid out as `[token, head, head_dim]`, like `v`.
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    max_context_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl KvCache {
    /// Allocates room for `max_context_len` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if an argument is zero, the size overflows or a buffer
    /// cannot be allocated.
    pub(crate) fn try_new(
        max_context_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, DecoderError> {
        let invalid = || {
            Qwen35Error::InvalidConfig(format!(
                "invalid cache size [{max_context_len}, {num_kv_heads}, {head_dim}]"
            ))
        };
        let size = max_context_len
            .checked_mul(num_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        // `vec!` would abort if the allocation fails.
        let (mut k, mut v) = (Vec::new(), Vec::new());
        k.try_reserve_exact(size).map_err(|_| invalid())?;
        v.try_reserve_exact(size).map_err(|_| invalid())?;
        Ok(Self {
            k,
            v,
            max_context_len,
            num_kv_heads,
            head_dim,
        })
    }

    /// Number of cached tokens.
    pub(crate) fn len(&self) -> usize {
        self.k.len() / (self.num_kv_heads * self.head_dim)
    }

    /// Forgets the cached tokens and keeps the buffers.
    pub(crate) fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
    }

    /// Appends the keys and values of one token, or changes nothing on an error.
    pub(crate) fn append(&mut self, k: &[f32], v: &[f32]) -> Result<(), DecoderError> {
        let size = self.num_kv_heads * self.head_dim;
        check_len("key", k.len(), size)?;
        check_len("value", v.len(), size)?;
        self.check_room(1)?;
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        Ok(())
    }

    fn check_room(&self, added: usize) -> Result<(), DecoderError> {
        if added > self.max_context_len - self.len() {
            return Err(DecoderError::ContextLengthExceeded {
                current: self.len(),
                added,
                max: self.max_context_len,
            });
        }
        Ok(())
    }

    /// Key and value of `head` for every cached token, oldest first.
    fn entries(&self, head: usize) -> impl Iterator<Item = (&[f32], &[f32])> {
        let size = self.num_kv_heads * self.head_dim;
        let range = head * self.head_dim..(head + 1) * self.head_dim;
        let tokens = self.k.chunks_exact(size).zip(self.v.chunks_exact(size));
        tokens.map(move |(k, v)| (&k[range.clone()], &v[range.clone()]))
    }
}

/// Sizes that a layer shares with its scratch buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dims {
    hidden: usize,
    intermediate: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

/// Buffers for one token, reused across tokens and layers of the same sizes.
#[derive(Debug)]
pub(crate) struct AttentionScratch {
    dims: Dims,
    heads: HeadBuffers,
    mlp: MlpScratch,
}

#[derive(Debug)]
struct HeadBuffers {
    /// Query and output gate of each head in turn.
    query_gate: Vec<f32>,
    /// Normalized and rotated query of one head.
    query: Vec<f32>,
    raw_key: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    /// Attention weight of each cached token.
    probs: Vec<f32>,
    output: Vec<f32>,
}

impl AttentionScratch {
    /// Allocates the buffers to run `layer` with caches of up to `len` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if the attention weights cannot be allocated.
    pub(crate) fn try_new(layer: &FullAttentionLayer, len: usize) -> Result<Self, DecoderError> {
        let dims = layer.dims;
        Ok(Self {
            dims,
            heads: HeadBuffers {
                query_gate: vec![0.0; dims.num_heads * dims.head_dim * 2],
                query: vec![0.0; dims.head_dim],
                raw_key: vec![0.0; dims.num_kv_heads * dims.head_dim],
                key: vec![0.0; dims.num_kv_heads * dims.head_dim],
                value: vec![0.0; dims.num_kv_heads * dims.head_dim],
                probs: try_zeros("attention weights", len)?,
                output: vec![0.0; dims.num_heads * dims.head_dim],
            },
            mlp: MlpScratch::new(&layer.mlp),
        })
    }
}

/// Decoder layer with gated softmax attention over grouped key/value heads.
#[derive(Debug)]
pub(crate) struct FullAttentionLayer {
    dims: Dims,
    eps: f32,
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_proj: Bf16Matrix,
    k_proj: Bf16Matrix,
    v_proj: Bf16Matrix,
    o_proj: Bf16Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    mlp: MlpWeights,
}

impl FullAttentionLayer {
    /// Loads layer `layer_idx`, whose tensors must have the shapes that `cfg` implies.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidConfig`] if `cfg` has no such full attention layer, a zero size,
    /// impossible head sizes or an `rms_norm_eps` that is not positive and finite as `f32`, and
    /// [`DecoderError::Weights`] for a tensor that is missing or has another shape or dtype.
    pub(crate) fn from_weights(
        cfg: &TextConfig,
        layer_idx: usize,
        weights: &Qwen35Weights,
    ) -> Result<Self, DecoderError> {
        if cfg.layer_types.get(layer_idx) != Some(&LayerType::FullAttention) {
            let reason = format!("layer {layer_idx} is not full attention");
            return Err(Qwen35Error::InvalidConfig(reason).into());
        }
        let eps = cfg.rms_norm_eps as f32;
        if !(eps.is_finite() && eps > 0.0) {
            let reason = "rms_norm_eps must be positive and finite as f32";
            return Err(Qwen35Error::InvalidConfig(reason.to_string()).into());
        }
        let dims = Dims {
            hidden: cfg.hidden_size,
            intermediate: cfg.intermediate_size,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
        };
        // The query projection has the largest size; there are at most as many key/value heads.
        let query_gate = dims
            .num_heads
            .checked_mul(dims.head_dim)
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n > 0 && dims.num_heads.is_multiple_of(dims.num_kv_heads))
            .ok_or_else(|| {
                Qwen35Error::InvalidConfig(format!("invalid attention heads: {dims:?}"))
            })?;
        let (query, key) = (query_gate / 2, dims.num_kv_heads * dims.head_dim);

        let prefix = format!("model.language_model.layers.{layer_idx}.");
        let vector = |name: &str, len| load_f32_1d(weights, &format!("{prefix}{name}.weight"), len);
        let matrix = |name: &str, rows, cols| {
            let name = format!("{prefix}self_attn.{name}.weight");
            Bf16Matrix::load(weights, &name, rows, cols)
        };
        Ok(Self {
            dims,
            eps,
            input_layernorm: vector("input_layernorm", dims.hidden)?,
            post_attention_layernorm: vector("post_attention_layernorm", dims.hidden)?,
            q_proj: matrix("q_proj", query_gate, dims.hidden)?,
            k_proj: matrix("k_proj", key, dims.hidden)?,
            v_proj: matrix("v_proj", key, dims.hidden)?,
            o_proj: matrix("o_proj", dims.hidden, query)?,
            q_norm: vector("self_attn.q_norm", dims.head_dim)?,
            k_norm: vector("self_attn.k_norm", dims.head_dim)?,
            mlp: MlpWeights::load(weights, &prefix, dims.hidden, dims.intermediate)?,
        })
    }

    /// Runs the layer on `[token, hidden]` states and writes states of the same shape to `out`.
    ///
    /// The tokens are text, at positions `position..`, and follow those in `cache`. `position` can
    /// differ from the length of `cache`, as an image spans fewer positions than tokens.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::ContextLengthExceeded`] if the tokens do not fit in `cache`, and
    /// [`DecoderError::InvalidInput`] if the arguments do not match the layer or each other. Both
    /// leave `cache` and `out` as they were.
    pub(crate) fn forward(
        &self,
        hidden: &[f32],
        rope: &TextRope,
        position: usize,
        cache: &mut KvCache,
        scratch: &mut AttentionScratch,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        self.check_inputs(hidden, rope, position, cache, scratch, out)?;
        let AttentionScratch { heads, mlp, .. } = scratch;
        let size = self.dims.hidden;
        let tokens = hidden.chunks_exact(size).zip(out.chunks_exact_mut(size));
        for ((x, out), position) in tokens.zip(position..) {
            rms_norm_zero_centered(x, &self.input_layernorm, self.eps, &mut mlp.normed)?;
            self.attend(&mlp.normed, rope, position, cache, heads, out)?;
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
    pub(crate) fn forward_self_attn(
        &self,
        hidden: &[f32],
        rope: &TextRope,
        position: usize,
        cache: &mut KvCache,
        scratch: &mut AttentionScratch,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        self.check_inputs(hidden, rope, position, cache, scratch, out)?;
        let size = self.dims.hidden;
        let tokens = hidden.chunks_exact(size).zip(out.chunks_exact_mut(size));
        for ((x, out), position) in tokens.zip(position..) {
            self.attend(x, rope, position, cache, &mut scratch.heads, out)?;
        }
        Ok(())
    }

    /// Checks everything that could fail later, so that an error leaves the cache unchanged.
    fn check_inputs(
        &self,
        hidden: &[f32],
        rope: &TextRope,
        position: usize,
        cache: &KvCache,
        scratch: &AttentionScratch,
        out: &[f32],
    ) -> Result<(), DecoderError> {
        let dims = &self.dims;
        check_len("layer output", out.len(), hidden.len())?;
        check_len("rotary head", rope.head_dim(), dims.head_dim)?;
        let seq_len = hidden.len() / dims.hidden;
        let checks = [
            (
                seq_len > 0 && hidden.len().is_multiple_of(dims.hidden),
                "hidden states must be whole tokens",
            ),
            (
                (cache.num_kv_heads, cache.head_dim) == (dims.num_kv_heads, dims.head_dim),
                "cache is for other heads",
            ),
            (
                scratch.dims == *dims && scratch.heads.probs.len() >= cache.max_context_len,
                "scratch buffers are for another layer or a shorter cache",
            ),
            (
                position.checked_add(seq_len).is_some(),
                "position overflows",
            ),
        ];
        if let Some((_, reason)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(DecoderError::InvalidInput(reason.to_string()));
        }
        cache.check_room(seq_len)
    }

    /// Attends from one normalized token to itself and the cached ones, which keeps it causal.
    fn attend(
        &self,
        x: &[f32],
        rope: &TextRope,
        position: usize,
        cache: &mut KvCache,
        buf: &mut HeadBuffers,
        out: &mut [f32],
    ) -> Result<(), DecoderError> {
        let head_dim = self.dims.head_dim;
        let position = [position; 3];
        self.q_proj.matvec(x, &mut buf.query_gate)?;
        self.k_proj.matvec(x, &mut buf.raw_key)?;
        self.v_proj.matvec(x, &mut buf.value)?;
        let raw_keys = buf.raw_key.chunks_exact(head_dim);
        for (raw, key) in raw_keys.zip(buf.key.chunks_exact_mut(head_dim)) {
            rms_norm_zero_centered(raw, &self.k_norm, self.eps, key)?;
            rope.apply_3d(position, key)?;
        }
        cache.append(&buf.key, &buf.value)?;

        let scaling = (head_dim as f64).powf(-0.5) as f32;
        let heads_per_kv_head = self.dims.num_heads / self.dims.num_kv_heads;
        let probs = &mut buf.probs[..cache.len()];
        let heads = buf.query_gate.chunks_exact(2 * head_dim);
        let heads = heads.zip(buf.output.chunks_exact_mut(head_dim));
        for (head, (query_gate, output)) in heads.enumerate() {
            let (raw, gate) = query_gate.split_at(head_dim);
            rms_norm_zero_centered(raw, &self.q_norm, self.eps, &mut buf.query)?;
            rope.apply_3d(position, &mut buf.query)?;
            let kv_head = head / heads_per_kv_head;
            for (score, (key, _)) in probs.iter_mut().zip(cache.entries(kv_head)) {
                let dot: f32 = buf.query.iter().zip(key).map(|(q, k)| q * k).sum();
                *score = dot * scaling;
            }
            softmax(probs);
            output.fill(0.0);
            for (prob, (_, value)) in probs.iter().zip(cache.entries(kv_head)) {
                for (out, v) in output.iter_mut().zip(value) {
                    *out += prob * v;
                }
            }
            for (out, gate) in output.iter_mut().zip(gate) {
                *out *= sigmoid(*gate);
            }
        }
        self.o_proj.matvec(&buf.output, out)
    }
}

/// Replaces scores by their softmax; an empty slice stays empty.
///
/// Subtracting the maximum keeps the exponentials finite and their sum at least 1.
fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        sum += *score;
    }
    for score in scores {
        *score /= sum;
    }
}
