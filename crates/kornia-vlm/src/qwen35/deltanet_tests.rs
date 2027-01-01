use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use safetensors::{tensor::TensorView, Dtype, SafeTensors};

use super::decoder_tests::{assert_close, max_abs_diff, probe, tiny_config};
use super::deltanet::{softplus, DeltaNetScratch, DeltaNetState, GatedDeltaNetLayer};
use super::ops::DecoderError;
use super::weights::{f32_from_bf16, Qwen35Weights, WeightsError};
use super::*;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const CONFIG: &str = include_str!("../../tests/fixtures/qwen35/pr2_tiny_config.json");
const MODEL: &[u8] = include_bytes!("../../tests/fixtures/qwen35/pr2_tiny_model.safetensors");
const PREFIX: &str = "model.language_model.layers.0.";
/// Hidden size of the tiny checkpoint.
const HIDDEN: usize = 16;
/// Largest accepted difference from the reference activations.
const TOLERANCE: f32 = 2e-6;
const QKV: &str = "linear_attn.in_proj_qkv.weight";
const RATE: &str = "linear_attn.in_proj_b.weight";
const CONV: &str = "linear_attn.conv1d.weight";
const A_LOG: &str = "linear_attn.A_log";
const NORM: &str = "linear_attn.norm.weight";
/// Tensors that may be stored in bf16 or f32.
const FLEXIBLE: [&str; 6] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    CONV,
    A_LOG,
    "linear_attn.dt_bias",
    NORM,
];
/// Tensors that must be stored in bf16.
const MATRICES: [&str; 8] = [
    QKV,
    "linear_attn.in_proj_z.weight",
    RATE,
    "linear_attn.in_proj_a.weight",
    "linear_attn.out_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

type Tensor = (Dtype, Vec<usize>, Vec<u8>);

/// Dtype, shape and bytes of the tensors of layer 0, to be changed before writing a checkpoint.
#[derive(Clone)]
struct Checkpoint(BTreeMap<String, Tensor>);

impl Checkpoint {
    fn tiny() -> TestResult<Self> {
        let tensors = SafeTensors::deserialize(MODEL)?.tensors().into_iter();
        let entry = |(name, t): (String, TensorView)| {
            let name = name.strip_prefix(PREFIX)?.to_string();
            Some((name, (t.dtype(), t.shape().to_vec(), t.data().to_vec())))
        };
        Ok(Self(tensors.filter_map(entry).collect()))
    }

    /// Pseudorandom weights in `[-0.5, 0.5)` with the shapes that `cfg` implies.
    fn random(cfg: &TextConfig) -> Self {
        let (hidden, mlp) = (cfg.hidden_size, cfg.intermediate_size);
        let (v_heads, head_v_dim) = (cfg.linear_num_value_heads, cfg.linear_value_head_dim);
        let value = v_heads * head_v_dim;
        let conv = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + value;
        let flexible = [
            vec![hidden],
            vec![hidden],
            vec![conv, 1, cfg.linear_conv_kernel_dim],
            vec![v_heads],
            vec![v_heads],
            vec![head_v_dim],
        ];
        let matrices = [
            [conv, hidden],
            [value, hidden],
            [v_heads, hidden],
            [v_heads, hidden],
            [hidden, value],
            [mlp, hidden],
            [mlp, hidden],
            [hidden, mlp],
        ];
        let shapes = flexible.into_iter().chain(matrices.map(|m| m.to_vec()));
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as f32 / 256.0 - 0.5
        };
        let mut tensors = BTreeMap::new();
        for (name, shape) in FLEXIBLE.into_iter().chain(MATRICES).zip(shapes) {
            let len = shape.iter().product::<usize>();
            let data = (0..len).flat_map(|_| bf16_bytes(random())).collect();
            tensors.insert(name.to_string(), (Dtype::BF16, shape, data));
        }
        Self(tensors)
    }

    fn tensor(&mut self, name: &str) -> TestResult<&mut Tensor> {
        Ok(self.0.get_mut(name).ok_or("tensor")?)
    }

    fn values(&self, name: &str) -> TestResult<Vec<f32>> {
        let (dtype, _, data) = self.0.get(name).ok_or("tensor")?;
        Ok(match dtype {
            Dtype::F32 => {
                let values = data.as_chunks().0.iter();
                values.map(|b| f32::from_le_bytes(*b)).collect()
            }
            _ => {
                let bits = data.as_chunks().0.iter();
                bits.map(|b| f32_from_bf16(u16::from_le_bytes(*b)))
                    .collect()
            }
        })
    }

    /// Replaces the value at each flat index and keeps the dtype.
    fn edit(&mut self, name: &str, change: impl Fn(usize, f32) -> f32) -> TestResult {
        let values = self.values(name)?.into_iter().enumerate();
        let values = values.map(|(i, v)| change(i, v));
        let (dtype, _, data) = self.tensor(name)?;
        *data = match dtype {
            Dtype::F32 => values.flat_map(f32::to_le_bytes).collect(),
            _ => values.flat_map(bf16_bytes).collect(),
        };
        Ok(())
    }

    fn weights(&self) -> TestResult<(tempfile::TempDir, Qwen35Weights)> {
        let mut views = Vec::new();
        for (name, (dtype, shape, data)) in &self.0 {
            let view = TensorView::new(*dtype, shape.clone(), data)?;
            views.push((format!("{PREFIX}{name}"), view));
        }
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("model.safetensors"),
            safetensors::serialize(views, None)?,
        )?;
        let weights = Qwen35Weights::from_dir(dir.path())?;
        Ok((dir, weights))
    }

    fn layer(&self, cfg: &TextConfig) -> TestResult<Result<GatedDeltaNetLayer, DecoderError>> {
        let (_dir, weights) = self.weights()?;
        Ok(GatedDeltaNetLayer::from_weights(cfg, 0, &weights))
    }
}

fn bf16_bytes(value: f32) -> [u8; 2] {
    ((value.to_bits() >> 16) as u16).to_le_bytes()
}

/// The tiny configuration with other sizes, in the order of the arguments: convolution kernel,
/// key heads and their size, value heads and their size.
fn config_with_heads(sizes: [usize; 5]) -> TestResult<TextConfig> {
    let mut cfg = tiny_config()?;
    [
        cfg.linear_conv_kernel_dim,
        cfg.linear_num_key_heads,
        cfg.linear_key_head_dim,
        cfg.linear_num_value_heads,
        cfg.linear_value_head_dim,
    ] = sizes;
    Ok(cfg)
}

/// A layer with what it needs to run.
struct Runner {
    layer: GatedDeltaNetLayer,
    state: DeltaNetState,
    scratch: DeltaNetScratch,
}

impl Runner {
    fn new(checkpoint: &Checkpoint, cfg: &TextConfig) -> TestResult<Self> {
        let layer = checkpoint.layer(cfg)??;
        Ok(Self {
            state: DeltaNetState::try_new(cfg)?,
            scratch: DeltaNetScratch::new(&layer),
            layer,
        })
    }

    fn tiny() -> TestResult<Self> {
        Self::new(&Checkpoint::tiny()?, &tiny_config()?)
    }

    fn forward(&mut self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let mut out = vec![9.0; hidden.len()];
        self.layer
            .forward(hidden, &mut self.state, &mut self.scratch, &mut out)?;
        Ok(out)
    }

    fn linear_attn(&mut self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let mut out = vec![9.0; hidden.len()];
        self.layer
            .forward_linear_attn(hidden, &mut self.state, &mut self.scratch, &mut out)?;
        Ok(out)
    }
}

/// The inputs of the prefill and of the decode step.
fn six_tokens() -> TestResult<Vec<f32>> {
    Ok([
        probe("prefill", "layer_0_in")?,
        probe("decode_step_1", "layer_0_in")?,
    ]
    .concat())
}

/// Different finite values for `tokens` tokens.
fn some_tokens(tokens: usize) -> Vec<f32> {
    let value = |i: usize| ((i * 37 + i / HIDDEN) % 23) as f32 / 8.0 - 1.3;
    (0..tokens * HIDDEN).map(value).collect()
}

/// Attention outputs of a whole sequence in f64, from the closed form of each step.
fn attention_in_f64(
    checkpoint: &Checkpoint,
    cfg: &TextConfig,
    hidden: &[f32],
) -> TestResult<Vec<f32>> {
    let load = |name: &str| -> TestResult<Vec<f64>> {
        Ok(checkpoint
            .values(name)?
            .into_iter()
            .map(f64::from)
            .collect())
    };
    let kernel = cfg.linear_conv_kernel_dim;
    let (k_heads, k_dim) = (cfg.linear_num_key_heads, cfg.linear_key_head_dim);
    let (v_heads, v_dim) = (cfg.linear_num_value_heads, cfg.linear_value_head_dim);
    let key_dim = k_heads * k_dim;
    let project = |name: &str| -> TestResult<Vec<Vec<f64>>> {
        let matrix = load(name)?;
        let row = |x: &[f32], row: &[f64]| -> f64 {
            x.iter().zip(row).map(|(x, w)| f64::from(*x) * w).sum()
        };
        let tokens = hidden.chunks(HIDDEN);
        Ok(tokens
            .map(|x| matrix.chunks(HIDDEN).map(|r| row(x, r)).collect())
            .collect())
    };
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let (qkv, z) = (project(QKV)?, project(MATRICES[1])?);
    let (b, a) = (project(RATE)?, project(MATRICES[3])?);
    let (conv, out_proj) = (load(CONV)?, load(MATRICES[4])?);
    let (a_log, dt_bias, norm) = (load(A_LOG)?, load(FLEXIBLE[4])?, load(NORM)?);

    let mut states = vec![vec![vec![0.0; v_dim]; k_dim]; v_heads];
    let mut out = Vec::new();
    for t in 0..qkv.len() {
        let mixed = |channel: usize| {
            // The last weight of a channel is for token `t`; there is nothing before token 0.
            let lags = 0..kernel.min(t + 1);
            let term = |lag: usize| conv[(channel + 1) * kernel - 1 - lag] * qkv[t - lag][channel];
            let sum: f64 = lags.map(term).sum();
            sum * sigmoid(sum)
        };
        let unit = |offset: usize| -> Vec<f64> {
            let x: Vec<f64> = (offset..offset + k_dim).map(mixed).collect();
            let norm = (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            x.iter().map(|x| x / norm).collect()
        };
        let mut heads = Vec::new();
        for (head, state) in states.iter_mut().enumerate() {
            let k_head = head * k_heads / v_heads;
            let (query, key) = (unit(k_head * k_dim), unit(key_dim + k_head * k_dim));
            let decay = (-a_log[head].exp() * (a[t][head] + dt_bias[head]).exp().ln_1p()).exp();
            let rate = sigmoid(b[t][head]);
            let reads: Vec<f64> = (0..v_dim)
                .map(|v| {
                    let value = mixed(2 * key_dim + head * v_dim + v);
                    let old: f64 = (0..k_dim).map(|k| decay * state[k][v] * key[k]).sum();
                    let new = (1.0 - rate) * old + rate * value;
                    let mut read = 0.0;
                    for k in 0..k_dim {
                        state[k][v] = decay * state[k][v] + key[k] * (new - old);
                        read += state[k][v] * query[k] / (k_dim as f64).sqrt();
                    }
                    read
                })
                .collect();
            let mean = reads.iter().map(|x| x * x).sum::<f64>() / v_dim as f64;
            let scale = (mean + f64::from(cfg.rms_norm_eps as f32)).sqrt();
            for (v, read) in reads.iter().enumerate() {
                let gate = z[t][head * v_dim + v];
                heads.push(read / scale * norm[v] * gate * sigmoid(gate));
            }
        }
        for row in out_proj.chunks(heads.len()) {
            out.push(row.iter().zip(&heads).map(|(w, x)| w * x).sum::<f64>() as f32);
        }
    }
    Ok(out)
}

#[test]
fn linear_attention_layer_matches_the_reference() -> TestResult {
    let (mut attention, mut whole) = (Runner::tiny()?, Runner::tiny()?);
    for (step, tokens) in [("prefill", 5), ("decode_step_1", 1)] {
        let normed = probe(step, "layer_0_input_norm")?;
        let hidden = probe(step, "layer_0_in")?;
        let len = tokens * HIDDEN;
        assert_eq!((normed.len(), hidden.len()), (len, len));
        for (name, got) in [
            ("layer_0_linear_attn", attention.linear_attn(&normed)?),
            ("layer_0", whole.forward(&hidden)?),
        ] {
            let what = format!("{step} {name}");
            assert_close(&what, &got, &probe(step, name)?, TOLERANCE);
        }
    }
    Ok(())
}

#[test]
fn attention_matches_f64_for_other_sizes() -> TestResult {
    // More tokens than the tiny reference has, and different key and value sizes. The kernel of 1
    // has no convolution state.
    let hidden = some_tokens(70);
    for sizes in [
        [3, 2, 3, 4, 5],
        [1, 1, 4, 3, 2],
        [2, 3, 2, 3, 6],
        [1, 2, 5, 6, 1],
        [6, 1, 1, 2, 3],
    ] {
        let mut cfg = config_with_heads(sizes)?;
        // Not the epsilon of the query and key normalization, and large enough to matter.
        cfg.rms_norm_eps = 1e-3;
        let mut checkpoint = Checkpoint::random(&cfg);
        // Tiny queries and keys are where the epsilon of their normalization matters.
        for scale in [1.0, 1e-3] {
            checkpoint.edit(QKV, |_, v| v * scale)?;
            let mut runner = Runner::new(&checkpoint, &cfg)?;
            let expected = attention_in_f64(&checkpoint, &cfg, &hidden)?;
            let size = expected.iter().fold(0.0, |max: f32, v| max.max(v.abs()));
            assert!(size > 0.0, "{sizes:?} x {scale}: outputs up to {size}");
            let got = runner.linear_attn(&hidden)?;
            let what = format!("{sizes:?} x {scale}, outputs up to {size}");
            assert_close(&what, &got, &expected, 5e-6 * size);
            let conv_dim = 2 * sizes[1] * sizes[2] + sizes[3] * sizes[4];
            assert_eq!(runner.state.conv_state.len(), conv_dim * (sizes[0] - 1));
        }
    }
    Ok(())
}

#[test]
fn splitting_a_sequence_does_not_change_the_output() -> TestResult {
    let hidden = six_tokens()?;
    let run = |chunks: &[usize]| -> TestResult<(Vec<f32>, DeltaNetState)> {
        let mut runner = Runner::tiny()?;
        let (mut out, mut rest) = (Vec::new(), &hidden[..]);
        for &len in chunks {
            let (chunk, after) = rest.split_at(len * HIDDEN);
            out.extend(runner.forward(chunk)?);
            rest = after;
        }
        assert!(rest.is_empty());
        Ok((out, runner.state))
    };
    let (expected, state) = run(&[5, 1])?;
    for chunks in [&[3, 2, 1][..], &[1; 6], &[6]] {
        let what = format!("chunks {chunks:?} against [5, 1]");
        let (out, other) = run(chunks)?;
        assert_close(&what, &out, &expected, 0.0);
        assert_eq!(other.conv_state, state.conv_state);
        assert_eq!(other.recurrent_state, state.recurrent_state);
    }
    Ok(())
}

#[test]
fn layer_requires_each_of_its_tensors() -> TestResult {
    let (checkpoint, cfg) = (Checkpoint::tiny()?, tiny_config()?);
    let mut names = [&FLEXIBLE[..], &MATRICES].concat();
    names.sort_unstable();
    assert_eq!(names.len(), 14);
    assert!(checkpoint.0.keys().eq(names.iter()));
    for name in names {
        let mut broken = checkpoint.clone();
        broken.0.remove(name).ok_or("tensor")?;
        match broken.layer(&cfg)?.unwrap_err() {
            DecoderError::Weights(WeightsError::MissingTensor(missing)) => {
                assert_eq!(missing, format!("{PREFIX}{name}"));
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn layer_rejects_other_shapes() -> TestResult {
    let (checkpoint, cfg) = (Checkpoint::tiny()?, tiny_config()?);
    // The same bytes as a row vector, a transposed matrix, or a convolution without its middle
    // dimension or with permuted ones.
    let mut cases = vec![
        (CONV, vec![64, 4]),
        (CONV, vec![4, 1, 64]),
        (CONV, vec![1, 64, 4]),
        (CONV, vec![64, 4, 1]),
    ];
    for name in [&FLEXIBLE[..], &MATRICES].concat() {
        let mut shape = checkpoint.0[name].1.clone();
        match shape.len() {
            1 => shape.insert(0, 1),
            2 => shape.reverse(),
            _ => continue,
        }
        cases.push((name, shape));
    }
    assert_eq!(cases.len(), 17);
    for (name, shape) in cases {
        let mut broken = checkpoint.clone();
        let original = std::mem::replace(&mut broken.tensor(name)?.1, shape.clone());
        assert_ne!(shape, original);
        match broken.layer(&cfg)?.unwrap_err() {
            DecoderError::Weights(WeightsError::UnexpectedShape {
                name: n,
                expected,
                got,
            }) => assert_eq!(
                (n, expected, got),
                (format!("{PREFIX}{name}"), original, shape)
            ),
            other => panic!("{name}: {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn layer_rejects_other_dtypes() -> TestResult {
    let (checkpoint, cfg) = (Checkpoint::tiny()?, tiny_config()?);
    let flexible = FLEXIBLE.map(|name| (name, Dtype::F16, "f32"));
    let matrices = MATRICES.map(|name| (name, Dtype::F32, "bf16"));
    for (name, dtype, target) in flexible.into_iter().chain(matrices) {
        let mut broken = checkpoint.clone();
        let (stored, shape, data) = broken.tensor(name)?;
        *stored = dtype;
        let size = if dtype == Dtype::F32 { 4 } else { 2 };
        *data = vec![0; shape.iter().product::<usize>() * size];
        let DecoderError::Weights(err) = broken.layer(&cfg)?.unwrap_err() else {
            panic!("{name}")
        };
        assert!(matches!(err, WeightsError::InvalidDType { .. }), "{err:?}");
        let expected = format!("cannot read tensor `{PREFIX}{name}` of dtype {dtype} as {target}");
        assert_eq!(err.to_string(), expected);
    }
    Ok(())
}

#[test]
fn f32_tensors_keep_all_their_bits() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    // Odd mantissas, so that a detour through any shorter format changes every value.
    let value = |i: usize| f32::from_bits(0x3f2a_aaab + 2 * i as u32);
    for name in [A_LOG, NORM] {
        assert_eq!(checkpoint.tensor(name)?.0, Dtype::F32);
        checkpoint.edit(name, |i, _| value(i))?;
    }
    let layer = checkpoint.layer(&tiny_config()?)??;
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let expected: Vec<f32> = (0..8).map(value).collect();
    assert_eq!(bits(&layer.a_log), bits(&expected[..4]));
    assert_eq!(bits(&layer.norm), bits(&expected));
    Ok(())
}

#[test]
fn layer_rejects_configs_it_cannot_run() -> TestResult {
    let (_dir, weights) = Checkpoint::tiny()?.weights()?;
    let error = |cfg: &TextConfig, layer: usize| match GatedDeltaNetLayer::from_weights(
        cfg, layer, &weights,
    ) {
        Err(DecoderError::Config(Qwen35Error::InvalidConfig(reason))) => reason,
        other => panic!("{other:?}"),
    };
    let cfg = tiny_config()?;
    for layer in [3, 4] {
        let expected = format!("layer {layer} is not linear attention");
        assert_eq!(error(&cfg, layer), expected);
    }
    // Layer 1 is linear attention too, but this checkpoint has only the tensors of layer 0.
    match GatedDeltaNetLayer::from_weights(&cfg, 1, &weights) {
        Err(DecoderError::Weights(WeightsError::MissingTensor(name))) => {
            assert!(name.starts_with("model.language_model.layers.1."), "{name}");
        }
        other => panic!("{other:?}"),
    }
    // The last two are positive and finite, but infinite and zero as f32.
    for eps in [0.0, -1e-6, f64::NAN, f64::INFINITY, 1e39, 1e-46] {
        let mut cfg = cfg.clone();
        cfg.rms_norm_eps = eps;
        let expected = "rms_norm_eps must be positive and finite as f32";
        assert_eq!(error(&cfg, 0), expected, "{eps}");
    }
    let mut empty = cfg.clone();
    empty.hidden_size = 0;
    assert!(error(&empty, 0).contains("has an empty shape"));
    let mut empty = cfg;
    empty.intermediate_size = 0;
    assert!(error(&empty, 0).contains("has an empty shape"));
    Ok(())
}

#[test]
fn an_unsupported_activation_fails_validation() {
    let json = CONFIG.replace(r#""hidden_act": "silu""#, r#""hidden_act": "gelu""#);
    assert_ne!(json, CONFIG);
    assert_eq!(
        Qwen35Config::from_json_str(&json).unwrap_err().to_string(),
        r#"invalid config: unsupported text hidden_act "gelu", expected silu"#
    );
}

#[test]
fn layer_and_state_reject_bad_head_sizes() -> TestResult {
    let (_dir, weights) = Checkpoint::tiny()?.weights()?;
    let max = usize::MAX;
    for sizes in [
        [0, 2, 8, 4, 8],
        [4, 0, 8, 4, 8],
        [4, 2, 0, 4, 8],
        [4, 2, 8, 0, 8],
        [4, 2, 8, 4, 0],
        // Value heads that are no multiple of the key heads.
        [4, 3, 8, 4, 8],
        [4, 4, 8, 2, 8],
        // Each product overflows: all keys, all values, twice the keys, all channels, the
        // convolution weights and the recurrent state. Most would wrap to a small size.
        [1, 2, max / 2 + 2, 2, 1],
        [1, 1, 1, 2, max / 2 + 2],
        [1, 1, max / 2 + 2, 1, 1],
        [1, 1, 1, 1, max],
        [max / 4 + 2, 1, 1, 1, 2],
        [1, 1, max / 3 + 1, 1, 3],
    ] {
        let cfg = config_with_heads(sizes)?;
        let [kernel, k_heads, k_dim, v_heads, v_dim] = sizes;
        let expected = format!(
            "invalid config: invalid linear attention sizes: Dims {{ hidden: 16, intermediate: 32, \
             conv_kernel: {kernel}, num_k_heads: {k_heads}, head_k_dim: {k_dim}, \
             num_v_heads: {v_heads}, head_v_dim: {v_dim} }}"
        );
        let state = DeltaNetState::try_new(&cfg).unwrap_err();
        assert_eq!(state.to_string(), expected);
        let layer = GatedDeltaNetLayer::from_weights(&cfg, 0, &weights).unwrap_err();
        assert_eq!(layer.to_string(), expected);
    }
    Ok(())
}

#[test]
fn state_reports_a_failed_allocation() -> TestResult {
    // The convolution state, then the recurrent one, has almost the most bytes that a `Vec` can
    // ask for, which no allocator grants, or more.
    let quarter = isize::MAX as usize / 16;
    let root = 1 << (usize::BITS / 2 - 2);
    for (sizes, buffer) in [
        ([quarter + 1, 1, 1, 1, 2], "convolution states"),
        ([2 * quarter + 1, 1, 1, 1, 2], "convolution states"),
        ([1, 1, root, 1, 2 * root - 1], "recurrent states"),
        ([1, 1, 2 * root, 1, 2 * root], "recurrent states"),
    ] {
        let err = DeltaNetState::try_new(&config_with_heads(sizes)?).unwrap_err();
        assert!(
            matches!(&err, DecoderError::Config(Qwen35Error::InvalidConfig(reason))
                if reason.starts_with("no room for ") && reason.ends_with(buffer)),
            "{sizes:?}: {err:?}"
        );
    }
    Ok(())
}

#[test]
fn reset_forgets_the_tokens_and_keeps_the_buffers() -> TestResult {
    let hidden = six_tokens()?;
    let mut runner = Runner::tiny()?;
    let buffers =
        |s: &DeltaNetState| [&s.conv_state, &s.recurrent_state].map(|b| (b.as_ptr(), b.capacity()));
    let initial = buffers(&runner.state);
    let expected = runner.forward(&hidden)?;
    assert_ne!(runner.forward(&hidden)?, expected);
    assert_eq!(buffers(&runner.state), initial);
    runner.state.reset();
    assert_eq!(runner.state.conv_state, [0.0; 64 * 3]);
    assert_eq!(runner.state.recurrent_state, [0.0; 4 * 8 * 8]);
    assert_eq!(buffers(&runner.state), initial);
    assert_eq!(runner.forward(&hidden)?, expected);
    Ok(())
}

#[test]
fn convolution_state_holds_the_last_inputs() -> TestResult {
    // Channel 0 sees the first hidden element, the other channels see nothing.
    let mut checkpoint = Checkpoint::tiny()?;
    checkpoint.edit(QKV, |i, _| f32::from(i == 0))?;
    let mut runner = Runner::new(&checkpoint, &tiny_config()?)?;
    for (token, expected) in [
        (1.0, [0.0, 0.0, 1.0]),
        (2.0, [0.0, 1.0, 2.0]),
        (3.0, [1.0, 2.0, 3.0]),
        (4.0, [2.0, 3.0, 4.0]),
    ] {
        runner.linear_attn(&[token; HIDDEN])?;
        assert_eq!(runner.state.conv_state[..3], expected);
        assert_eq!(runner.state.conv_state[3..], [0.0; 63 * 3]);
    }
    Ok(())
}

#[test]
fn consecutive_value_heads_share_a_key_head() -> TestResult {
    for k_head in 0..2 {
        // Without its keys, exactly the two value heads of the group remember nothing.
        let keys = 16 + k_head * 8..16 + (k_head + 1) * 8;
        let mut checkpoint = Checkpoint::tiny()?;
        checkpoint.edit(
            QKV,
            |i, v| if keys.contains(&(i / HIDDEN)) { 0.0 } else { v },
        )?;
        let mut runner = Runner::new(&checkpoint, &tiny_config()?)?;
        runner.linear_attn(&some_tokens(3))?;
        for (v_head, state) in runner.state.recurrent_state.chunks(64).enumerate() {
            let empty = state.iter().all(|s| *s == 0.0);
            assert_eq!(empty, v_head / 2 == k_head, "{k_head} {v_head}");
        }
    }
    Ok(())
}

#[test]
fn output_norm_weight_is_the_whole_factor() -> TestResult {
    let run = |weight: f32| -> TestResult<Vec<f32>> {
        let mut checkpoint = Checkpoint::tiny()?;
        checkpoint.edit(NORM, |_, _| weight)?;
        Ok(Runner::new(&checkpoint, &tiny_config()?)?.linear_attn(&some_tokens(3))?)
    };
    // An offset of 1 would let the values through.
    assert!(run(0.0)?.iter().all(|v| *v == 0.0));
    let (once, twice) = (run(1.0)?, run(2.0)?);
    assert!(max_abs_diff(&once, &[0.0; 3 * HIDDEN]) > 1e-2);
    let doubled: Vec<f32> = once.iter().map(|v| 2.0 * v).collect();
    assert_eq!(twice, doubled);
    Ok(())
}

#[test]
fn softplus_is_stable_for_large_inputs() {
    assert_eq!(softplus(100.0), 100.0);
    assert_eq!(softplus(1e30), 1e30);
    assert_eq!(softplus(-1e30), 0.0);
    let tiny = softplus(-100.0);
    assert!(tiny > 0.0 && tiny < 1e-43, "{tiny:e}");
    let expected = [2f32.ln(), 4f32.ln(), (4f32 / 3.0).ln()];
    let got = [0.0, 3f32.ln(), -(3f32.ln())].map(softplus);
    assert_close("softplus", &got, &expected, 1e-6);
}

#[test]
fn extreme_decays_and_rates_stay_finite() -> TestResult {
    let hidden = some_tokens(40);
    let bias = FLEXIBLE[4];
    // The state is kept whole or dropped at each token.
    for value in [-100.0, 100.0] {
        let mut checkpoint = Checkpoint::tiny()?;
        checkpoint.edit(bias, |_, _| value)?;
        let mut runner = Runner::new(&checkpoint, &tiny_config()?)?;
        assert!(runner.forward(&hidden)?.iter().all(|v| v.is_finite()));
        let state = &runner.state.recurrent_state;
        assert!(state.iter().all(|v| v.is_finite()));
    }
    // The sigmoid of the rate is exactly 0 or 1: the state ignores the token or takes its value.
    for value in [-25.0, 25.0] {
        let mut checkpoint = Checkpoint::tiny()?;
        checkpoint.edit(RATE, |_, _| value)?;
        let mut runner = Runner::new(&checkpoint, &tiny_config()?)?;
        let out = runner.forward(&[1.0; HIDDEN])?;
        assert!(out.iter().all(|v| v.is_finite()), "{value}: {out:?}");
        let state = &runner.state.recurrent_state;
        assert!(state.iter().all(|v| v.is_finite()), "{value}");
        assert_eq!(state.iter().all(|v| *v == 0.0), value < 0.0, "{value}");
    }
    // A zero token has no direction to normalize.
    let mut runner = Runner::tiny()?;
    assert_eq!(runner.forward(&[0.0; HIDDEN])?, [0.0; HIDDEN]);
    Ok(())
}

#[test]
fn errors_leave_the_state_and_the_output_unchanged() -> TestResult {
    let (checkpoint, cfg) = (Checkpoint::tiny()?, tiny_config()?);
    let layer = checkpoint.layer(&cfg)??;
    let mut wide = cfg.clone();
    wide.intermediate_size = 64;
    let whole = "hidden states must be whole tokens";
    let heads = "state is for a layer of other sizes";
    let buffers = "scratch buffers are for a layer of other sizes";
    let tiny = [4, 2, 8, 4, 8];
    let other = config_with_heads([4, 1, 8, 4, 8])?;
    // Hidden and output lengths, sizes of the state, configuration of the scratch buffers. Some
    // states have buffers of the right lengths, but for another arrangement of the heads.
    let cases = [
        ((16, 16), tiny, &cfg, None),
        ((48, 48), tiny, &cfg, None),
        ((0, 0), tiny, &cfg, Some(whole)),
        ((15, 15), tiny, &cfg, Some(whole)),
        ((33, 33), tiny, &cfg, Some(whole)),
        (
            (32, 16),
            tiny,
            &cfg,
            Some("layer output has length 16, expected 32"),
        ),
        (
            (32, 48),
            tiny,
            &cfg,
            Some("layer output has length 48, expected 32"),
        ),
        ((32, 32), [3, 2, 8, 4, 8], &cfg, Some(heads)),
        ((32, 32), [4, 1, 16, 4, 8], &cfg, Some(heads)),
        ((32, 32), [4, 4, 4, 4, 8], &cfg, Some(heads)),
        ((32, 32), [4, 2, 8, 2, 16], &cfg, Some(heads)),
        ((32, 32), [4, 2, 8, 8, 4], &cfg, Some(heads)),
        ((32, 32), tiny, &wide, Some(buffers)),
        ((32, 32), tiny, &other, Some(buffers)),
    ];
    for ((hidden, out), sizes, scratch_cfg, expected) in cases {
        let what = format!("{hidden} {out} {sizes:?}");
        let scratch_layer = Checkpoint::random(scratch_cfg).layer(scratch_cfg)??;
        let mut scratch = DeltaNetScratch::new(&scratch_layer);
        for run in [
            GatedDeltaNetLayer::forward,
            GatedDeltaNetLayer::forward_linear_attn,
        ] {
            let mut state = DeltaNetState::try_new(&config_with_heads(sizes)?)?;
            state.conv_state.fill(0.5);
            state.recurrent_state.fill(0.25);
            let mut out = vec![9.0; out];
            let result = run(
                &layer,
                &vec![1.0; hidden],
                &mut state,
                &mut scratch,
                &mut out,
            );
            let unchanged = state.conv_state.iter().all(|v| *v == 0.5)
                && state.recurrent_state.iter().all(|v| *v == 0.25)
                && out.iter().all(|v| *v == 9.0);
            assert_eq!(unchanged, expected.is_some(), "{what}");
            match expected {
                None => result?,
                Some(reason) => {
                    let expected = format!("invalid decoder input: {reason}");
                    assert_eq!(result.unwrap_err().to_string(), expected, "{what}");
                }
            }
        }
    }
    Ok(())
}
