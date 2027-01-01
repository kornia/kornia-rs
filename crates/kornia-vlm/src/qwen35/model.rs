//! Text decoder of the dense Qwen3.5 checkpoints and the state it keeps between calls.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::attention::{AttentionScratch, FullAttentionLayer, KvCache};
use super::deltanet::{DeltaNetScratch, DeltaNetState, GatedDeltaNetLayer};
use super::ops::{load_f32_1d, rms_norm_zero_centered, try_zeros};
use super::ops::{Bf16Matrix, DecoderError, TextRope};
use super::weights::Qwen35Weights;
use super::{LayerType, Qwen35Config, Qwen35Error};
use crate::hub::{snapshot_commit, HubClient};

/// Id of the next model, so that a state can remember its own.
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
enum Layer {
    Linear(GatedDeltaNetLayer),
    Full(FullAttentionLayer),
}

/// What one layer remembers, with its buffers for one token.
#[derive(Debug)]
pub(super) enum LayerState {
    Linear(DeltaNetState, DeltaNetScratch),
    Full(KvCache, AttentionScratch),
}

/// Tokens that a [`Qwen35Model`] has seen, in buffers that never grow.
///
/// Created by [`Qwen35Model::new_state`] and usable only with that model.
pub struct Qwen35State {
    model_id: u64,
    max_context_len: usize,
    position: usize,
    /// Set while the layers run, so that it stays set if one of them fails.
    poisoned: bool,
    pub(super) layers: Vec<LayerState>,
    /// Input and output of a layer for one token.
    hidden: Vec<f32>,
    out: Vec<f32>,
    logits: Vec<f32>,
}

impl fmt::Debug for Qwen35State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen35State")
            .field("position", &self.position)
            .field("max_context_len", &self.max_context_len)
            .field("poisoned", &self.poisoned)
            .finish_non_exhaustive()
    }
}

impl Qwen35State {
    /// Forgets all tokens and any earlier error, and keeps the buffers.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerState::Linear(state, _) => state.reset(),
                LayerState::Full(cache, _) => cache.reset(),
            }
        }
        self.position = 0;
        self.poisoned = false;
    }

    /// Number of tokens seen since the state was created or reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Largest number of tokens that the state can hold.
    pub fn max_context_len(&self) -> usize {
        self.max_context_len
    }
}

/// Unquantized Qwen3.5 text decoder on the CPU.
///
/// The matrices stay in bf16, half the size of `f32`; the arithmetic is in `f32`.
pub struct Qwen35Model {
    id: u64,
    config: Qwen35Config,
    embed_tokens: Bf16Matrix,
    layers: Vec<Layer>,
    rope: TextRope,
    norm: Vec<f32>,
    eps: f32,
    /// Output projection, or `None` if it is `embed_tokens`.
    lm_head: Option<Bf16Matrix>,
}

impl fmt::Debug for Qwen35Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen35Model")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Qwen35Model {
    /// Loads `config.json` and the text weights of a checkpoint directory.
    ///
    /// # Arguments
    ///
    /// * `dir` - Directory with `config.json` and either `model.safetensors` or
    ///   `model.safetensors.index.json` and the files that it lists
    ///
    /// # Returns
    ///
    /// The model, with all its weights in memory.
    ///
    /// # Errors
    ///
    /// Returns an error of [`Qwen35Config::from_file`], [`Qwen35Error::Io`] or
    /// [`Qwen35Error::Json`] if a weight file or its index cannot be read, and
    /// [`Qwen35Error::Weights`] if a file or the index is invalid or a tensor is missing or has the
    /// wrong shape or dtype: weight matrices must be bf16, and all other tensors bf16 or `f32`.
    /// The buffers of the weights use `vec!`, which aborts if they cannot be allocated.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Qwen35Error> {
        let dir = dir.as_ref();
        let config = Qwen35Config::from_file(dir.join("config.json"))?;
        let weights = Qwen35Weights::from_dir(dir).map_err(DecoderError::from)?;
        Ok(Self::from_weights(config, &weights)?)
    }

    /// Loads a Hub repository, from the local cache when present.
    ///
    /// All files come from the commit of `config.json`, even if the branch moves during the
    /// download.
    ///
    /// # Arguments
    ///
    /// * `repo_id` - Repository, such as `Qwen/Qwen3.5-0.8B`
    /// * `revision` - Branch, tag or commit; `None` is the default branch
    ///
    /// # Returns
    ///
    /// The model, with all its weights in memory.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Hub`] if a file cannot be resolved, or an error of
    /// [`from_dir`](Self::from_dir). The buffers of the weights use `vec!`, which aborts if they
    /// cannot be allocated.
    pub fn from_hub(repo_id: &str, revision: Option<&str>) -> Result<Self, Qwen35Error> {
        Self::from_client(&HubClient::new()?, repo_id, revision)
    }

    /// Loads a Hub repository through `client`; otherwise like [`from_hub`](Self::from_hub).
    pub(super) fn from_client(
        client: &HubClient,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<Self, Qwen35Error> {
        let config = client.download_file(repo_id, "config.json", revision)?;
        // An unsupported checkpoint fails here, before its weights are downloaded.
        Qwen35Config::from_file(&config)?;
        let commit = snapshot_commit(&config).or(revision);
        Qwen35Weights::from_hub(client, repo_id, commit).map_err(DecoderError::from)?;
        // One snapshot directory holds the files of one commit, so nothing else can be read.
        Self::from_dir(config.parent().unwrap_or(&config))
    }

    /// Loads the text tensors, which must have the shapes that `config` implies.
    fn from_weights(config: Qwen35Config, weights: &Qwen35Weights) -> Result<Self, DecoderError> {
        let text = &config.text_config;
        let (vocab, hidden) = (text.vocab_size, text.hidden_size);
        let matrix = |name: &str| Bf16Matrix::load(weights, name, vocab, hidden);
        let layer = |(i, layer_type): (usize, &LayerType)| match layer_type {
            LayerType::LinearAttention => {
                GatedDeltaNetLayer::from_weights(text, i, weights).map(Layer::Linear)
            }
            LayerType::FullAttention => {
                FullAttentionLayer::from_weights(text, i, weights).map(Layer::Full)
            }
        };
        let layers = text.layer_types.iter().enumerate().map(layer);
        Ok(Self {
            id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            embed_tokens: matrix("model.language_model.embed_tokens.weight")?,
            layers: layers.collect::<Result<_, DecoderError>>()?,
            rope: TextRope::new(text)?,
            norm: load_f32_1d(weights, "model.language_model.norm.weight", hidden)?,
            eps: text.rms_norm_eps as f32,
            lm_head: (!config.tie_word_embeddings)
                .then(|| matrix("lm_head.weight"))
                .transpose()?,
            config,
        })
    }

    /// Configuration of the checkpoint.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// Allocates an empty state for up to `max_context_len` tokens.
    ///
    /// Each token of context takes `8 * num_key_value_heads * head_dim` bytes in every full
    /// attention layer: 24 KiB in total for Qwen3.5-0.8B.
    ///
    /// # Arguments
    ///
    /// * `max_context_len` - Most tokens that the state can hold, prompt and answer together; from
    ///   1 to `max_position_embeddings`
    ///
    /// # Returns
    ///
    /// A state without tokens, usable only with this model.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidInput`] if `max_context_len` is zero or larger than
    /// `max_position_embeddings`, and [`Qwen35Error::InvalidConfig`] if a buffer cannot be
    /// allocated. The small scratch buffers inside a layer use `vec!`, which aborts instead.
    pub fn new_state(&self, max_context_len: usize) -> Result<Qwen35State, Qwen35Error> {
        let text = &self.config.text_config;
        let max = text.max_position_embeddings;
        if !(1..=max).contains(&max_context_len) {
            let reason = format!("max_context_len {max_context_len} is not in 1..={max}");
            return Err(Qwen35Error::InvalidInput(reason));
        }
        let state = |layer: &Layer| {
            Ok(match layer {
                Layer::Linear(layer) => {
                    LayerState::Linear(DeltaNetState::try_new(text)?, DeltaNetScratch::new(layer))
                }
                Layer::Full(layer) => LayerState::Full(
                    KvCache::try_new(max_context_len, text.num_key_value_heads, text.head_dim)?,
                    AttentionScratch::try_new(layer, max_context_len)?,
                ),
            })
        };
        let layers = self.layers.iter().map(state);
        Ok(Qwen35State {
            model_id: self.id,
            max_context_len,
            position: 0,
            poisoned: false,
            layers: layers.collect::<Result<_, DecoderError>>()?,
            hidden: try_zeros("hidden states", text.hidden_size)?,
            out: try_zeros("hidden states", text.hidden_size)?,
            logits: try_zeros("logits", text.vocab_size)?,
        })
    }

    /// Runs `token_ids` after the tokens in `state` and returns the logits of the token that
    /// follows them.
    ///
    /// A prompt can be run at once or in parts, and an answer token by token. A successful call
    /// allocates nothing. Image and video placeholders are run like any other token.
    ///
    /// Activations that are `NaN` or infinite, for example because of damaged weights, are not an
    /// error. They can spoil the logits, even if these are finite, and can stay in `state` until
    /// [`Qwen35State::reset`]. Damaged weights can produce them again after a reset.
    ///
    /// # Arguments
    ///
    /// * `token_ids` - Ids of the tokens to add, at least one and each less than `vocab_size`
    /// * `state` - Tokens seen so far, from [`new_state`](Self::new_state) of this model; the call
    ///   adds `token_ids` to it
    ///
    /// # Returns
    ///
    /// The `vocab_size` logits, indexed by token id. They are borrowed from `state`, and the next
    /// call overwrites them.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::InvalidInput`] if `state` is from another model, `token_ids` is
    /// empty or an id is not less than `vocab_size`, and [`Qwen35Error::ContextLengthExceeded`] if
    /// the tokens do not fit. These leave `state` as it was. After any other error, every call
    /// returns [`Qwen35Error::InvalidInput`] until [`Qwen35State::reset`].
    pub fn forward<'a>(
        &self,
        token_ids: &[u32],
        state: &'a mut Qwen35State,
    ) -> Result<&'a [f32], Qwen35Error> {
        self.check_inputs(token_ids, state)?;
        state.poisoned = true;
        for &id in token_ids {
            self.run_layers(id as usize, state)?;
            state.position += 1;
        }
        rms_norm_zero_centered(&state.hidden, &self.norm, self.eps, &mut state.out)?;
        let lm_head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        lm_head.matvec(&state.out, &mut state.logits)?;
        state.poisoned = false;
        Ok(&state.logits)
    }

    /// Checks everything that a caller can get wrong, before any layer changes its state.
    fn check_inputs(&self, token_ids: &[u32], state: &Qwen35State) -> Result<(), Qwen35Error> {
        let vocab_size = self.config.text_config.vocab_size;
        let reason = if state.model_id != self.id {
            "the state is from another model".to_string()
        } else if state.poisoned {
            "the state must be reset after an error".to_string()
        } else if token_ids.is_empty() {
            "token_ids is empty".to_string()
        } else if let Some(id) = token_ids.iter().find(|&&id| id as usize >= vocab_size) {
            format!("token id {id} is not less than vocab_size {vocab_size}")
        } else if token_ids.len() > state.max_context_len.saturating_sub(state.position) {
            return Err(Qwen35Error::ContextLengthExceeded {
                current: state.position,
                added: token_ids.len(),
                max: state.max_context_len,
            });
        } else {
            return Ok(());
        };
        Err(Qwen35Error::InvalidInput(reason))
    }

    /// Runs one token through all layers and leaves the result in `state.hidden`.
    fn run_layers(&self, id: usize, state: &mut Qwen35State) -> Result<(), DecoderError> {
        let (hidden, out) = (&mut state.hidden, &mut state.out);
        self.embed_tokens.read_row(id, hidden)?;
        for (layer, layer_state) in self.layers.iter().zip(&mut state.layers) {
            match (layer, layer_state) {
                (Layer::Linear(layer), LayerState::Linear(state, scratch)) => {
                    layer.forward(hidden, state, scratch, out)?;
                }
                (Layer::Full(layer), LayerState::Full(cache, scratch)) => {
                    layer.forward(hidden, &self.rope, state.position, cache, scratch, out)?;
                }
                _ => return Err(DecoderError::InvalidInput("state of another layer".into())),
            }
            std::mem::swap(hidden, out);
        }
        Ok(())
    }
}
