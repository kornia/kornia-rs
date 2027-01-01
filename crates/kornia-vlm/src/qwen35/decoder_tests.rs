use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde_json::Value;

use super::attention::{AttentionScratch, FullAttentionLayer, KvCache};
use super::ops::*;
use super::weights::{Qwen35Weights, WeightsError};
use super::*;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const CONFIG_0_8B: &str = include_str!("../../tests/fixtures/qwen35/config_0.8b.json");
pub(super) const CONFIG: &str = include_str!("../../tests/fixtures/qwen35/pr2_tiny_config.json");
const MODEL: &[u8] = include_bytes!("../../tests/fixtures/qwen35/pr2_tiny_model.safetensors");
pub(super) const ORACLE: &str = include_str!("../../tests/fixtures/qwen35/pr2_tiny_oracle.json");
const LAYER: usize = 3;
const PREFIX: &str = "model.language_model.layers.3.";
/// Largest accepted difference from the reference activations.
const TOLERANCE: f32 = 2e-6;
const NORMS: [&str; 2] = ["input_layernorm", "post_attention_layernorm"];
const MLP: [&str; 3] = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
const HEAD_NORMS: [&str; 2] = ["self_attn.q_norm", "self_attn.k_norm"];
const ATTENTION: [&str; 4] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
];

fn full_name(name: &str) -> String {
    format!("{PREFIX}{name}.weight")
}

/// Dtype, shape and bytes of each tensor, to be changed before writing a checkpoint.
#[derive(Clone)]
pub(super) struct Checkpoint(pub(super) BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>);

impl Checkpoint {
    pub(super) fn tiny() -> TestResult<Self> {
        let tensors = SafeTensors::deserialize(MODEL)?.tensors();
        let entry = |(name, t): (String, TensorView)| {
            (name, (t.dtype(), t.shape().to_vec(), t.data().to_vec()))
        };
        Ok(Self(tensors.into_iter().map(entry).collect()))
    }

    fn tensor(&mut self, name: &str) -> TestResult<&mut (Dtype, Vec<usize>, Vec<u8>)> {
        Ok(self.0.get_mut(&full_name(name)).ok_or("tensor")?)
    }

    /// Overwrites the elements of a bf16 tensor for which `select(row, col)` holds; the elements
    /// of a vector are rows.
    fn fill(
        &mut self,
        name: &str,
        value: f32,
        select: impl Fn(usize, usize) -> bool,
    ) -> TestResult {
        let (_, shape, data) = self.tensor(name)?;
        let cols = shape.get(1).copied().unwrap_or(1);
        let bits = ((value.to_bits() >> 16) as u16).to_le_bytes();
        for (i, element) in data.as_chunks_mut().0.iter_mut().enumerate() {
            if select(i / cols, i % cols) {
                *element = bits;
            }
        }
        Ok(())
    }

    fn layer(&self) -> TestResult<Result<FullAttentionLayer, DecoderError>> {
        let (config, (_dir, weights)) = (tiny_config()?, self.weights()?);
        Ok(FullAttentionLayer::from_weights(&config, LAYER, &weights))
    }

    pub(super) fn weights(&self) -> TestResult<(tempfile::TempDir, Qwen35Weights)> {
        let mut views = Vec::new();
        for (name, (dtype, shape, data)) in &self.0 {
            views.push((name, TensorView::new(*dtype, shape.clone(), data)?));
        }
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("model.safetensors"),
            safetensors::serialize(views, None)?,
        )?;
        let weights = Qwen35Weights::from_dir(dir.path())?;
        Ok((dir, weights))
    }
}

pub(super) fn tiny_config() -> TestResult<TextConfig> {
    Ok(Qwen35Config::from_json_str(CONFIG)?.text_config)
}

/// Loads the MLP of the tiny full attention layer with the sizes of its configuration.
fn load_mlp(checkpoint: &Checkpoint) -> TestResult<Result<MlpWeights, DecoderError>> {
    let (config, (_dir, weights)) = (tiny_config()?, checkpoint.weights()?);
    let (hidden, intermediate) = (config.hidden_size, config.intermediate_size);
    Ok(MlpWeights::load(&weights, PREFIX, hidden, intermediate))
}

fn load_norm(checkpoint: &Checkpoint, name: &str) -> TestResult<Result<Vec<f32>, DecoderError>> {
    let (config, (_dir, weights)) = (tiny_config()?, checkpoint.weights()?);
    Ok(load_f32_1d(&weights, &full_name(name), config.hidden_size))
}

/// The error of loading `name`, one of [`NORMS`] or [`MLP`].
fn load_error(checkpoint: &Checkpoint, name: &str) -> TestResult<DecoderError> {
    let err = if NORMS.contains(&name) {
        load_norm(checkpoint, name)?.err()
    } else {
        load_mlp(checkpoint)?.err()
    };
    Ok(err.ok_or_else(|| format!("{name} loads"))?)
}

/// The tiny full attention layer with what it needs to run.
struct Runner {
    layer: FullAttentionLayer,
    rope: TextRope,
    cache: KvCache,
    scratch: AttentionScratch,
}

impl Runner {
    fn new(checkpoint: &Checkpoint, max_context_len: usize) -> TestResult<Self> {
        let config = tiny_config()?;
        let layer = checkpoint.layer()??;
        let cache = KvCache::try_new(max_context_len, config.num_key_value_heads, config.head_dim)?;
        Ok(Self {
            rope: TextRope::new(&config)?,
            scratch: AttentionScratch::try_new(&layer, max_context_len)?,
            cache,
            layer,
        })
    }

    fn forward(&mut self, hidden: &[f32], position: usize) -> Result<Vec<f32>, DecoderError> {
        let mut out = vec![0.0; hidden.len()];
        let (cache, scratch) = (&mut self.cache, &mut self.scratch);
        self.layer
            .forward(hidden, &self.rope, position, cache, scratch, &mut out)?;
        Ok(out)
    }

    fn self_attn(&mut self, hidden: &[f32], position: usize) -> Result<Vec<f32>, DecoderError> {
        let mut out = vec![0.0; hidden.len()];
        let (cache, scratch) = (&mut self.cache, &mut self.scratch);
        self.layer
            .forward_self_attn(hidden, &self.rope, position, cache, scratch, &mut out)?;
        Ok(out)
    }
}

/// Attention outputs of `hidden` from an empty cache, with the tiny checkpoint changed by `edit`.
fn self_attn_with(
    edit: impl Fn(&mut Checkpoint) -> TestResult,
    hidden: &[f32],
) -> TestResult<Vec<f32>> {
    let mut checkpoint = Checkpoint::tiny()?;
    edit(&mut checkpoint)?;
    Ok(Runner::new(&checkpoint, 6)?.self_attn(hidden, 0)?)
}

/// The reason why the configuration check and the rotary embedding both reject `config`.
fn rope_error(config: &Qwen35Config) -> TestResult<String> {
    let rope = &config.text_config.rope_parameters;
    let Err(Qwen35Error::InvalidConfig(reason)) = config.validate() else {
        return Err(format!("validate accepts {rope:?}").into());
    };
    match TextRope::new(&config.text_config) {
        Err(DecoderError::Config(Qwen35Error::InvalidConfig(r))) => assert_eq!(r, reason),
        other => panic!("{rope:?}: {other:?}"),
    }
    Ok(reason)
}

/// Flattened reference activations of one step.
pub(super) fn probe(step: &str, name: &str) -> TestResult<Vec<f32>> {
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let rows: Vec<Vec<f32>> = serde_json::from_value(oracle[step]["probes"][name].clone())?;
    Ok(rows.concat())
}

/// Largest absolute difference, or NaN if any difference is NaN.
pub(super) fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0.0f32;
    for (a, e) in actual.iter().zip(expected) {
        let diff = (a - e).abs();
        // `f32::max` would drop it.
        if diff.is_nan() {
            return f32::NAN;
        }
        max = max.max(diff);
    }
    max
}

pub(super) fn assert_close(what: &str, got: &[f32], expected: &[f32], tolerance: f32) {
    let diff = max_abs_diff(got, expected);
    println!("{what}: max abs diff {diff:e}");
    assert!(diff <= tolerance, "{what}: max abs diff {diff:e}");
}

#[test]
fn max_abs_diff_keeps_nan_and_every_error() {
    assert!(max_abs_diff(&[1.0, f32::NAN, 0.0], &[0.0; 3]).is_nan());
    assert!(max_abs_diff(&[0.0; 3], &[f32::NAN, 0.0, 1.0]).is_nan());
    assert!(max_abs_diff(&[f32::INFINITY, 0.0], &[f32::INFINITY, 0.0]).is_nan());
    assert_eq!(max_abs_diff(&[0.5, 0.0], &[0.0; 2]), 0.5);
    assert_eq!(max_abs_diff(&[0.0, -0.5], &[0.0; 2]), 0.5);
    assert_eq!(max_abs_diff(&[1.0, -2.0], &[1.0, -2.0]), 0.0);
}

#[test]
#[should_panic(expected = "max abs diff NaN")]
fn assert_close_rejects_nan() {
    assert_close("nan", &[f32::NAN, 0.0], &[0.0; 2], f32::INFINITY);
}

#[test]
fn norms_and_mlp_reject_other_dtypes() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    // Norms may be stored in f32, projections may not.
    let norms = NORMS.map(|name| (name, Dtype::F16, "f32"));
    for (name, dtype, target) in norms
        .into_iter()
        .chain(MLP.map(|name| (name, Dtype::F32, "bf16")))
    {
        let mut broken = checkpoint.clone();
        let tensor = broken.tensor(name)?;
        tensor.0 = dtype;
        if dtype == Dtype::F32 {
            tensor.2 = vec![0; tensor.2.len() * 2];
        }
        let DecoderError::Weights(err) = load_error(&broken, name)? else {
            panic!("{name}")
        };
        assert!(matches!(err, WeightsError::InvalidDType { .. }), "{err:?}");
        let name = full_name(name);
        let expected = format!("cannot read tensor `{name}` of dtype {dtype} as {target}");
        assert_eq!(err.to_string(), expected);
    }

    let mut single = checkpoint.clone();
    let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.1).collect();
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    *single.tensor(NORMS[0])? = (Dtype::F32, vec![16], data);
    assert_eq!(load_norm(&single, NORMS[0])??, values);
    Ok(())
}

#[test]
fn mlp_rejects_scratch_of_other_sizes() -> TestResult {
    let mlp = load_mlp(&Checkpoint::tiny()?)??;
    let mut scratch = MlpScratch::new(&mlp);
    mlp.forward(&mut scratch)?;
    scratch.normed.push(0.0);
    let result = mlp.forward(&mut scratch);
    assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
    scratch.normed.pop();
    scratch.out.push(0.0);
    let result = mlp.forward(&mut scratch);
    assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
    Ok(())
}

#[test]
fn bf16_matrix_multiplies_row_major() -> TestResult {
    let bits: Vec<u8> = [1.0f32, 2.0, -3.0, 0.5, 0.0, 4.0]
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let mut checkpoint = Checkpoint(BTreeMap::new());
    let tensor = (Dtype::BF16, vec![2, 3], bits);
    checkpoint.0.insert("m".into(), tensor);
    for (name, shape) in [
        ("no_cols", vec![2, 0]),
        ("no_rows", vec![0, 3]),
        ("empty", vec![0]),
    ] {
        let tensor = (Dtype::BF16, shape, Vec::new());
        checkpoint.0.insert(name.into(), tensor);
    }
    let (_dir, weights) = checkpoint.weights()?;

    let matrix = Bf16Matrix::load(&weights, "m", 2, 3)?;
    let mut out = [9.0; 2];
    matrix.matvec(&[1.0, 10.0, 100.0], &mut out)?;
    assert_eq!(out, [-279.0, 400.5]);
    for (cols, rows) in [(2, 2), (4, 2), (3, 1), (3, 3)] {
        let mut out = vec![9.0; rows];
        let result = matrix.matvec(&vec![1.0; cols], &mut out);
        assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
        assert!(out.iter().all(|v| *v == 9.0));
    }
    let err = matrix.matvec(&[1.0; 2], &mut [0.0; 2]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "invalid decoder input: matrix input has length 2, expected 3"
    );
    for (result, expected) in [
        (
            Bf16Matrix::load(&weights, "no_cols", 2, 0).map(drop),
            "invalid config: `no_cols` has an empty shape [2, 0]",
        ),
        (
            Bf16Matrix::load(&weights, "no_rows", 0, 3).map(drop),
            "invalid config: `no_rows` has an empty shape [0, 3]",
        ),
        (
            load_f32_1d(&weights, "empty", 0).map(drop),
            "invalid config: `empty` has an empty shape [0]",
        ),
    ] {
        assert_eq!(result.unwrap_err().to_string(), expected);
    }
    Ok(())
}

#[test]
fn bf16_reads_keep_the_bits_across_chunks() -> TestResult {
    // Every bit pattern; the length is not a multiple of the read buffer.
    let bits: Vec<u16> = (0..=u16::MAX).chain([0x7fc1]).collect();
    let data = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut checkpoint = Checkpoint(BTreeMap::new());
    let tensor = (Dtype::BF16, vec![bits.len()], data);
    checkpoint.0.insert("a".into(), tensor);
    let (_dir, weights) = checkpoint.weights()?;
    let mut read = vec![0; bits.len()];
    weights.read_bf16_into("a", &mut read)?;
    assert_eq!(read, bits);

    let mut short = [9; 3];
    assert!(matches!(
        weights.read_bf16_into("a", &mut short),
        Err(WeightsError::ShapeMismatch {
            expected: 65537,
            got: 3,
            ..
        })
    ));
    assert_eq!(short, [9; 3]);
    Ok(())
}

#[test]
fn rms_norm_offsets_its_weight_by_one() -> TestResult {
    // mean(x^2) = 12.5, so the denominator is 5 with this epsilon.
    let mut out = [0.0; 2];
    rms_norm_zero_centered(&[3.0, 4.0], &[0.5, -0.25], 12.5, &mut out)?;
    assert_close("rms norm", &out, &[0.9, 0.6], 1e-6);

    for (x, weight, out) in [(1, 2, 2), (3, 2, 2), (2, 2, 1), (2, 2, 3), (0, 0, 0)] {
        let (x, weight, mut out) = (vec![1.0; x], vec![0.0; weight], vec![0.0; out]);
        let result = rms_norm_zero_centered(&x, &weight, 1e-6, &mut out);
        assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
    }
    Ok(())
}

#[test]
fn activations_match_their_formulas() {
    let three = 3f32.ln();
    let got = [sigmoid(0.0), sigmoid(three), silu(three), silu(-three)];
    let expected = [0.5, 0.75, 0.75 * three, -0.25 * three];
    assert_close("activations", &got, &expected, 1e-6);
}

#[test]
fn add_assign_needs_equal_lengths() -> TestResult {
    let mut out = [1.0, -2.0];
    add_assign(&mut out, &[0.5, 4.0])?;
    assert_eq!(out, [1.5, 2.0]);
    for x in [&[1.0][..], &[1.0; 3]] {
        let result = add_assign(&mut out, x);
        assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
        assert_eq!(out, [1.5, 2.0]);
    }
    Ok(())
}

/// The published 0.8B configuration with other rotary sections, one pair per section entry.
fn config_with_sections(sections: [usize; 3], pairs: usize) -> TestResult<Qwen35Config> {
    let mut config = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    let text = &mut config.text_config;
    text.rope_parameters.mrope_section = sections;
    text.rope_parameters.partial_rotary_factor = 2.0 * pairs as f64 / text.head_dim as f64;
    Ok(config)
}

#[test]
fn rotary_sections_must_fit_their_slots() -> TestResult {
    // The last sections rotate all 256 dimensions of the head.
    for sections in [
        [11, 11, 10],
        [2, 1, 1],
        [1, 0, 0],
        [14, 10, 8],
        [1, 1, 0],
        [43, 43, 42],
    ] {
        let config = config_with_sections(sections, sections.iter().sum())?;
        config.validate()?;
        TextRope::new(&config.text_config)?;
    }
    let slots = "mrope_section height or width exceeds its interleaved slots";
    let cover = "mrope_section must cover partial_rotary_factor * head_dim";
    for (sections, pairs, expected) in [
        // Too much width, height, then each just above its limit.
        ([0, 0, 32], 32, slots),
        ([0, 12, 20], 32, slots),
        ([10, 12, 10], 32, slots),
        ([10, 11, 11], 32, slots),
        ([1, 2, 1], 4, slots),
        ([1, 0, 1], 2, slots),
        // Sections that fit but do not cover the rotated pairs, and a sum that overflows.
        ([10, 11, 10], 32, cover),
        ([12, 11, 10], 32, cover),
        ([usize::MAX, 1, 0], 2, cover),
    ] {
        let config = config_with_sections(sections, pairs)?;
        assert_eq!(rope_error(&config)?, expected, "{sections:?}");
    }
    // Rotating three dimensions is no whole number of pairs, one or 1e-10 of them is none.
    let none = "partial_rotary_factor * head_dim must rotate at least one pair";
    for (factor, sections, expected) in [
        (3.0 / 256.0, [1, 0, 0], cover),
        (1.0 / 256.0, [0, 0, 0], none),
        (1e-10, [0, 0, 0], none),
    ] {
        let mut config = config_with_sections(sections, 1)?;
        let rope = &mut config.text_config.rope_parameters;
        rope.partial_rotary_factor = factor;
        assert_eq!(rope_error(&config)?, expected, "{factor}");
    }
    Ok(())
}

#[test]
fn rope_parameters_must_be_supported_and_in_range() -> TestResult {
    let valid = config_with_sections([11, 11, 10], 32)?;
    for factor in [0.0, -0.25, 258.0 / 256.0, f64::NAN, f64::INFINITY] {
        let mut config = valid.clone();
        let rope = &mut config.text_config.rope_parameters;
        rope.partial_rotary_factor = factor;
        // They cover the 258 dimensions that the third factor would rotate in a head of 256.
        rope.mrope_section = [43, 43, 43];
        let expected = "partial_rotary_factor must be in (0, 1]";
        assert_eq!(rope_error(&config)?, expected);
    }
    // The last two are positive and finite, but zero and infinite as f32.
    let zero_or_infinite = [f64::INFINITY, f64::NEG_INFINITY, 1e-46, 1e39];
    for theta in [0.0, -1e7, f64::NAN].into_iter().chain(zero_or_infinite) {
        let mut config = valid.clone();
        config.text_config.rope_parameters.rope_theta = theta;
        let expected = "rope_theta must be positive and finite as f32";
        assert_eq!(rope_error(&config)?, expected);
    }
    // The first theta overflows a frequency, the second one only the angle of a large position.
    for theta in [1e-40, 1e-30] {
        let mut config = valid.clone();
        config.text_config.rope_parameters.rope_theta = theta;
        let expected = "rope_theta is too small for finite angles";
        assert_eq!(rope_error(&config)?, expected);
    }
    let mut config = valid.clone();
    config.text_config.rope_parameters.mrope_interleaved = false;
    let expected = "mrope_interleaved = false is not supported";
    assert_eq!(rope_error(&config)?, expected);

    let json = CONFIG_0_8B.replace(r#""rope_type": "default""#, r#""rope_type": "yarn""#);
    let expected = r#"unsupported rope_type "yarn", expected default"#;
    assert_eq!(rope_error(&serde_json::from_str(&json)?)?, expected);
    Ok(())
}

#[test]
fn rope_angles_are_finite_at_every_position() -> TestResult {
    let mut config = config_with_sections([11, 11, 10], 32)?;
    config.text_config.rope_parameters.rope_theta = 1e-10;
    config.validate()?;
    let mut head = [1.0; 256];
    TextRope::new(&config.text_config)?.apply_3d([usize::MAX; 3], &mut head)?;
    assert!(head.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn rope_rotates_each_pair_by_its_axis() -> TestResult {
    let pos = [2, 5, 9];
    // With the small base even the last pairs, where sections end early, rotate visibly.
    for (sections, theta) in [
        ([11, 11, 10], 1e7),
        ([14, 10, 8], 1e7),
        ([14, 10, 8], 100.0),
    ] {
        let mut config = config_with_sections(sections, 32)?.text_config;
        config.rope_parameters.rope_theta = theta;
        let rope = TextRope::new(&config)?;
        let mut axes = [0; 32];
        for k in 0..sections[1] {
            axes[1 + 3 * k] = 1;
        }
        for k in 0..sections[2] {
            axes[2 + 3 * k] = 2;
        }
        for (axis, &section) in sections.iter().enumerate() {
            assert_eq!(axes.iter().filter(|a| **a == axis).count(), section);
        }

        let input: Vec<f32> = (0..256).map(|i| 1.0 + (i % 7) as f32 * 0.25).collect();
        let mut head = input.clone();
        rope.apply_3d(pos, &mut head)?;
        for (i, axis) in axes.into_iter().enumerate() {
            let angle = pos[axis] as f64 / theta.powf(i as f64 / 32.0);
            let (a, b) = (f64::from(input[i]), f64::from(input[i + 32]));
            let expected = [
                a * angle.cos() - b * angle.sin(),
                b * angle.cos() + a * angle.sin(),
            ];
            for (got, expected) in [head[i], head[i + 32]].into_iter().zip(expected) {
                let diff = (f64::from(got) - expected).abs();
                assert!(diff < 2e-6, "{sections:?} pair {i}: {got} {expected}");
            }
        }
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&head[64..]), bits(&input[64..]));

        for len in [64, 255, 257] {
            let result = rope.apply_3d(pos, &mut vec![0.0; len]);
            assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
        }
    }
    Ok(())
}

#[test]
fn rope_matches_the_reference() -> TestResult {
    let config = tiny_config()?;
    let rope = TextRope::new(&config)?;
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let input: Vec<f32> = serde_json::from_value(oracle["rope"]["input"].clone())?;
    // Distinct axes, then positions at which another rounding of the frequencies shows.
    for (name, pos_thw) in [("small_3d", [2, 5, 9]), ("large_3d", [4096, 123, 262143])] {
        let case = &oracle["rope"][name];
        let saved: [usize; 3] = serde_json::from_value(case["pos_thw"].clone())?;
        assert_eq!(saved, pos_thw);
        let expected: Vec<f32> = serde_json::from_value(case["output"].clone())?;
        let mut head = input.clone();
        rope.apply_3d(pos_thw, &mut head)?;
        assert_close(name, &head, &expected, TOLERANCE);
        assert_eq!(head[8..], input[8..]);
        assert_eq!(expected[8..], input[8..]);
    }
    Ok(())
}

#[test]
fn norms_and_mlp_match_the_reference() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    let config = tiny_config()?;
    let (size, eps) = (config.hidden_size, config.rms_norm_eps as f32);
    let input_norm = load_norm(&checkpoint, "input_layernorm")??;
    let post_norm = load_norm(&checkpoint, "post_attention_layernorm")??;
    let mlp = load_mlp(&checkpoint)??;
    let mut scratch = MlpScratch::new(&mlp);
    for (step, tokens) in [("prefill", 5), ("decode_step_1", 1)] {
        let hidden = probe(step, "layer_3_in")?;
        // The reference attention output stands in for the attention.
        let mixed = probe(step, "layer_3_self_attn")?;
        assert_eq!((hidden.len(), mixed.len()), (tokens * size, tokens * size));
        let mut normed = vec![0.0; hidden.len()];
        let (mut mlp_out, mut layer_out) = (Vec::new(), Vec::new());
        let states = hidden.chunks(size).zip(mixed.chunks(size));
        for ((x, mixed), normed) in states.zip(normed.chunks_mut(size)) {
            rms_norm_zero_centered(x, &input_norm, eps, normed)?;
            let mut state = x.to_vec();
            add_assign(&mut state, mixed)?;
            rms_norm_zero_centered(&state, &post_norm, eps, &mut scratch.normed)?;
            mlp.forward(&mut scratch)?;
            mlp_out.extend_from_slice(&scratch.out);
            add_assign(&mut state, &scratch.out)?;
            layer_out.extend(state);
        }
        for (name, got) in [
            ("layer_3_input_norm", normed),
            ("layer_3_mlp", mlp_out),
            ("layer_3", layer_out),
        ] {
            let what = format!("{step} {name}");
            assert_close(&what, &got, &probe(step, name)?, TOLERANCE);
        }
    }
    Ok(())
}

#[test]
fn layer_requires_each_of_its_tensors() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    let names = [&NORMS[..], &HEAD_NORMS, &ATTENTION, &MLP].concat();
    let stored = checkpoint.0.keys().filter(|name| name.starts_with(PREFIX));
    assert_eq!((names.len(), stored.count()), (11, 11));
    for name in names {
        let mut broken = checkpoint.clone();
        broken.0.remove(&full_name(name)).ok_or("tensor")?;
        let err = broken.layer()?.unwrap_err();
        assert!(
            matches!(&err, DecoderError::Weights(WeightsError::MissingTensor(n)) if *n == full_name(name)),
            "{name}: {err:?}"
        );
    }
    Ok(())
}

#[test]
fn layer_rejects_other_shapes_and_dtypes() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    for name in [&NORMS[..], &HEAD_NORMS, &ATTENTION, &MLP].concat() {
        // The same bytes, as a transposed matrix or a row vector.
        let mut broken = checkpoint.clone();
        let (_, shape, _) = broken.tensor(name)?;
        let original = shape.clone();
        if shape.len() == 1 {
            shape.insert(0, 1);
        } else {
            shape.reverse();
        }
        let changed = shape.clone();
        assert_ne!(changed, original);
        match broken.layer()?.unwrap_err() {
            DecoderError::Weights(WeightsError::UnexpectedShape {
                name: n,
                expected,
                got,
            }) => assert_eq!((n, expected, got), (full_name(name), original, changed)),
            other => panic!("{name}: {other:?}"),
        }
    }
    // Norms may be stored in f32, projections may not.
    let vectors = [NORMS, HEAD_NORMS].concat().into_iter();
    let matrices = [&ATTENTION[..], &MLP].concat().into_iter();
    for (name, dtype, target) in vectors
        .map(|name| (name, Dtype::F16, "f32"))
        .chain(matrices.map(|name| (name, Dtype::F32, "bf16")))
    {
        let mut broken = checkpoint.clone();
        let tensor = broken.tensor(name)?;
        tensor.0 = dtype;
        if dtype == Dtype::F32 {
            tensor.2 = vec![0; tensor.2.len() * 2];
        }
        let DecoderError::Weights(err) = broken.layer()?.unwrap_err() else {
            panic!("{name}")
        };
        assert!(matches!(err, WeightsError::InvalidDType { .. }), "{err:?}");
        let name = full_name(name);
        let expected = format!("cannot read tensor `{name}` of dtype {dtype} as {target}");
        assert_eq!(err.to_string(), expected);
    }
    Ok(())
}

#[test]
fn layer_rejects_configs_it_cannot_run() -> TestResult {
    let (_dir, weights) = Checkpoint::tiny()?.weights()?;
    let config = tiny_config()?;
    for (layer, expected) in [
        (0, "invalid config: layer 0 is not full attention"),
        (4, "invalid config: layer 4 is not full attention"),
    ] {
        let err = FullAttentionLayer::from_weights(&config, layer, &weights).unwrap_err();
        assert_eq!(err.to_string(), expected);
    }
    for (heads, kv_heads, head_dim) in [
        (4, 0, 32),
        (4, 3, 32),
        (4, 8, 32),
        (0, 2, 32),
        (4, 2, 0),
        // Overflows when doubled for the gate, and before that.
        (4, 2, usize::MAX / 4),
        (4, 2, usize::MAX),
    ] {
        let mut broken = config.clone();
        broken.num_attention_heads = heads;
        broken.num_key_value_heads = kv_heads;
        broken.head_dim = head_dim;
        let err = FullAttentionLayer::from_weights(&broken, LAYER, &weights).unwrap_err();
        assert!(
            matches!(&err, DecoderError::Config(Qwen35Error::InvalidConfig(reason)) if reason.starts_with("invalid attention heads")),
            "[{heads}, {kv_heads}, {head_dim}]: {err:?}"
        );
    }
    Ok(())
}

#[test]
fn layer_rejects_an_epsilon_that_is_not_positive_and_finite() -> TestResult {
    let (_dir, weights) = Checkpoint::tiny()?.weights()?;
    let mut config = tiny_config()?;
    // The last two are positive and finite, but infinite and zero as f32.
    for eps in [0.0, -1e-6, f64::NAN, f64::INFINITY, 1e39, 1e-46] {
        config.rms_norm_eps = eps;
        let err = FullAttentionLayer::from_weights(&config, LAYER, &weights).unwrap_err();
        let expected = "invalid config: rms_norm_eps must be positive and finite as f32";
        assert_eq!(err.to_string(), expected, "{eps}");
    }
    // The smallest accepted one still keeps the norms of a zero token finite.
    config.rms_norm_eps = f64::from(f32::from_bits(1));
    let mut runner = Runner::new(&Checkpoint::tiny()?, 1)?;
    runner.layer = FullAttentionLayer::from_weights(&config, LAYER, &weights)?;
    assert_eq!(runner.forward(&[0.0; 16], 0)?, [0.0; 16]);
    Ok(())
}

#[test]
fn each_query_is_followed_by_its_own_gate() -> TestResult {
    let hidden = [1.0; 32];
    let unchanged = self_attn_with(|_| Ok(()), &hidden)?;
    for head in 0..4 {
        // A closed gate and a zeroed output projection of the same head have the same effect.
        let gate = (2 * head + 1) * 32..(2 * head + 2) * 32;
        let closed =
            |c: &mut Checkpoint| c.fill(ATTENTION[0], -100.0, |row, _| gate.contains(&row));
        let output = head * 32..(head + 1) * 32;
        let dropped =
            |c: &mut Checkpoint| c.fill(ATTENTION[3], 0.0, |_, col| output.contains(&col));
        let closed = self_attn_with(closed, &hidden)?;
        assert_eq!(closed, self_attn_with(dropped, &hidden)?, "head {head}");
        assert!(max_abs_diff(&unchanged, &closed) > 1e-3, "head {head}");
    }
    Ok(())
}

#[test]
fn consecutive_queries_share_a_key_value_head() -> TestResult {
    let hidden = [1.0; 32];
    let unchanged = self_attn_with(|_| Ok(()), &hidden)?;
    for kv_head in 0..2 {
        // Without its values, exactly the two query heads of the group output nothing.
        let values = kv_head * 32..(kv_head + 1) * 32;
        let no_values =
            |c: &mut Checkpoint| c.fill(ATTENTION[2], 0.0, |row, _| values.contains(&row));
        let outputs = kv_head * 64..(kv_head + 1) * 64;
        let dropped =
            |c: &mut Checkpoint| c.fill(ATTENTION[3], 0.0, |_, col| outputs.contains(&col));
        let no_values = self_attn_with(no_values, &hidden)?;
        assert_eq!(no_values, self_attn_with(dropped, &hidden)?, "{kv_head}");
        assert!(max_abs_diff(&unchanged, &no_values) > 1e-3, "{kv_head}");
    }
    Ok(())
}

#[test]
fn query_and_key_norms_are_zero_centered() -> TestResult {
    let hidden = probe("prefill", "layer_3_input_norm")?;
    let with_norms = |q: f32, k: f32| {
        let edit = |c: &mut Checkpoint| {
            c.fill(HEAD_NORMS[0], q, |_, _| true)?;
            c.fill(HEAD_NORMS[1], k, |_, _| true)
        };
        self_attn_with(edit, &hidden)
    };
    // A weight of -1 zeroes the queries or the keys, so every cached token counts the same.
    let uniform = with_norms(-1.0, -1.0)?;
    assert_eq!(with_norms(-1.0, 0.0)?, uniform);
    assert_eq!(with_norms(0.0, -1.0)?, uniform);
    let neutral = with_norms(0.0, 0.0)?;
    assert!(max_abs_diff(&neutral, &uniform) > 1e-3);
    // The scores depend only on the product of both scales.
    let (q, k) = (with_norms(1.0, 0.0)?, with_norms(0.0, 1.0)?);
    assert_close("scaled query or key", &q, &k, 1e-6);
    assert!(max_abs_diff(&neutral, &q) > 1e-3);
    // Such large scores would overflow an exponential.
    assert!(with_norms(100.0, 100.0)?.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn tokens_attend_only_to_the_past() -> TestResult {
    let hidden = probe("prefill", "layer_3_in")?;
    let run = |hidden: &[f32]| -> TestResult<Vec<f32>> {
        Ok(Runner::new(&Checkpoint::tiny()?, 5)?.forward(hidden, 0)?)
    };
    let expected = run(&hidden)?;
    for token in 0..5 {
        let mut changed = hidden.clone();
        for v in &mut changed[token * 16..(token + 1) * 16] {
            *v = 1.0 - *v;
        }
        let got = run(&changed)?;
        assert_eq!(got[..token * 16], expected[..token * 16], "{token}");
        for (later, (got, expected)) in got.chunks(16).zip(expected.chunks(16)).enumerate() {
            let changes = max_abs_diff(got, expected) > 1e-4;
            assert_eq!(changes, later >= token, "{token} -> {later}");
        }
    }
    Ok(())
}

#[test]
fn cache_rejects_bad_sizes() -> TestResult {
    // The largest buffer that a `Vec` can ask for, which no allocator grants, and one above it.
    let too_large = isize::MAX as usize / 4;
    // Twice this overflows to a size that could be allocated.
    let wraps_to_two = usize::MAX / 2 + 2;
    for (len, heads, dim) in [
        (0, 2, 4),
        (3, 0, 4),
        (3, 2, 0),
        (wraps_to_two, 2, 1),
        (wraps_to_two, 1, 2),
        (too_large, 1, 1),
        (too_large + 1, 1, 1),
    ] {
        let err = KvCache::try_new(len, heads, dim).unwrap_err();
        assert!(matches!(
            err,
            DecoderError::Config(Qwen35Error::InvalidConfig(_))
        ));
        let expected = format!("invalid config: invalid cache size [{len}, {heads}, {dim}]");
        assert_eq!(err.to_string(), expected);
    }

    let mut cache = KvCache::try_new(2, 2, 4)?;
    for (k, v) in [(7, 8), (8, 7), (16, 16), (0, 0)] {
        let result = cache.append(&vec![1.0; k], &vec![1.0; v]);
        assert!(matches!(result, Err(DecoderError::InvalidInput(_))));
        assert_eq!(cache.len(), 0);
    }
    Ok(())
}

#[test]
fn cache_never_reallocates() -> TestResult {
    let mut cache = KvCache::try_new(3, 2, 4)?;
    let buffers = |c: &KvCache| [&c.k, &c.v].map(|b| (b.as_ptr(), b.capacity()));
    let initial = buffers(&cache);
    assert!(initial.iter().all(|(_, capacity)| *capacity >= 3 * 2 * 4));
    for _ in 0..2 {
        for len in 1..=3 {
            cache.append(&[1.0; 8], &[2.0; 8])?;
            assert_eq!((cache.len(), buffers(&cache)), (len, initial));
        }
        cache.reset();
        assert_eq!((cache.len(), buffers(&cache)), (0, initial));
    }
    Ok(())
}

#[test]
fn cache_overflow_changes_nothing() -> TestResult {
    let mut cache = KvCache::try_new(2, 2, 4)?;
    assert_eq!(cache.len(), 0);
    for len in 1..=2 {
        cache.append(&[1.0; 8], &[1.0; 8])?;
        assert_eq!(cache.len(), len);
    }
    let err = cache.append(&[1.0; 8], &[1.0; 8]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "2 cached and 1 new tokens exceed the context length 2"
    );
    assert_eq!(cache.len(), 2);

    // Two tokens do not fit after five in a cache of six: not even the first one is added.
    let (prompt, next) = (
        probe("prefill", "layer_3_in")?,
        probe("decode_step_1", "layer_3_in")?,
    );
    let mut runner = Runner::new(&Checkpoint::tiny()?, 6)?;
    let first = runner.forward(&prompt, 0)?;
    let expected = runner.forward(&next, 5)?;
    for _ in 0..2 {
        runner.cache.reset();
        assert_eq!(runner.cache.len(), 0);
    }
    // The six tokens still in the buffers do not count any more.
    assert_eq!(runner.forward(&prompt, 0)?, first);
    for result in [
        runner.forward(&[1.0; 32], 5),
        runner.self_attn(&[1.0; 32], 5),
    ] {
        assert!(matches!(
            result,
            Err(DecoderError::ContextLengthExceeded {
                current: 5,
                added: 2,
                max: 6
            })
        ));
        assert_eq!(runner.cache.len(), 5);
    }
    assert_eq!(runner.forward(&next, 5)?, expected);
    assert_eq!(runner.cache.len(), 6);
    Ok(())
}

#[test]
fn rope_of_another_head_size_leaves_the_cache_unchanged() -> TestResult {
    let (prompt, next) = (
        probe("prefill", "layer_3_in")?,
        probe("decode_step_1", "layer_3_in")?,
    );
    let mut runner = Runner::new(&Checkpoint::tiny()?, 6)?;
    runner.forward(&prompt, 0)?;
    let expected = runner.forward(&next, 5)?;
    runner.cache.reset();
    runner.forward(&prompt, 0)?;

    let other = TextRope::new(&config_with_sections([11, 11, 10], 32)?.text_config)?;
    assert_eq!((runner.rope.head_dim(), other.head_dim()), (32, 256));
    let rope = std::mem::replace(&mut runner.rope, other);
    for result in [runner.forward(&next, 5), runner.self_attn(&next, 5)] {
        assert_eq!(
            result.unwrap_err().to_string(),
            "invalid decoder input: rotary head has length 256, expected 32"
        );
        assert_eq!(runner.cache.len(), 5);
    }
    runner.rope = rope;
    assert_eq!(runner.forward(&next, 5)?, expected);
    Ok(())
}

#[test]
fn layer_rejects_inputs_of_other_sizes() -> TestResult {
    let config = tiny_config()?;
    let layer = Checkpoint::tiny()?.layer()??;
    let rope = TextRope::new(&config)?;
    let mut wide = Checkpoint::tiny()?;
    let mut wide_config = config.clone();
    wide_config.intermediate_size = 64;
    for name in MLP {
        let (_, shape, data) = wide.tensor(name)?;
        let dim = shape.iter().position(|d| *d == 32).ok_or("dim")?;
        shape[dim] = 64;
        *data = data.repeat(2);
    }
    let (_dir, weights) = wide.weights()?;
    let wide = FullAttentionLayer::from_weights(&wide_config, LAYER, &weights)?;

    let whole = "hidden states must be whole tokens";
    let heads = "cache is for other heads";
    let buffers = "scratch buffers are for another layer or a shorter cache";
    let overflow = "position overflows";
    let max = usize::MAX;
    // Hidden and output lengths, position, cache heads and head size, length of the scratch cache.
    let cases = [
        ((32, 32, 0, (2, 32), 4), &layer, None),
        ((32, 32, 0, (2, 32), 5), &layer, None),
        ((16, 16, max - 1, (2, 32), 4), &layer, None),
        ((32, 32, max - 2, (2, 32), 4), &layer, None),
        ((16, 16, max, (2, 32), 4), &layer, Some(overflow)),
        ((32, 32, max - 1, (2, 32), 4), &layer, Some(overflow)),
        ((0, 0, 0, (2, 32), 4), &layer, Some(whole)),
        ((15, 15, 0, (2, 32), 4), &layer, Some(whole)),
        ((31, 31, 0, (2, 32), 4), &layer, Some(whole)),
        (
            (32, 16, 0, (2, 32), 4),
            &layer,
            Some("layer output has length 16, expected 32"),
        ),
        (
            (32, 48, 0, (2, 32), 4),
            &layer,
            Some("layer output has length 48, expected 32"),
        ),
        ((32, 32, 0, (4, 32), 4), &layer, Some(heads)),
        ((32, 32, 0, (2, 16), 4), &layer, Some(heads)),
        ((32, 32, 0, (4, 16), 4), &layer, Some(heads)),
        ((32, 32, 0, (2, 32), 3), &layer, Some(buffers)),
        ((32, 32, 0, (2, 32), 4), &wide, Some(buffers)),
    ];
    for (sizes, scratch_layer, expected) in cases {
        let (hidden, out, position, (heads, head_dim), scratch_len) = sizes;
        let (hidden, mut out) = (vec![1.0; hidden], vec![9.0; out]);
        let mut cache = KvCache::try_new(4, heads, head_dim)?;
        let mut scratch = AttentionScratch::try_new(scratch_layer, scratch_len)?;
        for run in [
            FullAttentionLayer::forward,
            FullAttentionLayer::forward_self_attn,
        ] {
            cache.reset();
            let result = run(
                &layer,
                &hidden,
                &rope,
                position,
                &mut cache,
                &mut scratch,
                &mut out,
            );
            let Some(reason) = expected else {
                result?;
                assert_eq!(cache.len(), hidden.len() / 16);
                assert!(out.iter().all(|v| v.is_finite()), "{sizes:?}");
                continue;
            };
            let expected = format!("invalid decoder input: {reason}");
            assert_eq!(result.unwrap_err().to_string(), expected, "{sizes:?}");
            assert_eq!(cache.len(), 0, "{sizes:?}");
            assert!(out.iter().all(|v| *v == 9.0), "{sizes:?}");
        }
    }
    Ok(())
}

#[test]
fn full_attention_layer_matches_the_reference() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    let mut attention = Runner::new(&checkpoint, 6)?;
    let mut whole = Runner::new(&checkpoint, 6)?;
    for (step, position, tokens) in [("prefill", 0, 5), ("decode_step_1", 5, 1)] {
        let (normed, hidden) = (
            probe(step, "layer_3_input_norm")?,
            probe(step, "layer_3_in")?,
        );
        assert_eq!((normed.len(), hidden.len()), (tokens * 16, tokens * 16));
        for (name, got) in [
            ("layer_3_self_attn", attention.self_attn(&normed, position)?),
            ("layer_3", whole.forward(&hidden, position)?),
        ] {
            let what = format!("{step} {name}");
            assert_close(&what, &got, &probe(step, name)?, TOLERANCE);
        }
    }
    Ok(())
}

#[test]
fn splitting_a_sequence_does_not_change_the_output() -> TestResult {
    let hidden = [
        probe("prefill", "layer_3_in")?,
        probe("decode_step_1", "layer_3_in")?,
    ]
    .concat();
    let run = |chunks: &[usize]| -> TestResult<Vec<f32>> {
        let mut runner = Runner::new(&Checkpoint::tiny()?, 6)?;
        let mut out = Vec::new();
        for &len in chunks {
            let start = runner.cache.len();
            out.extend(runner.forward(&hidden[start * 16..(start + len) * 16], start)?);
        }
        assert_eq!(runner.cache.len(), 6);
        Ok(out)
    };
    let expected = run(&[5, 1])?;
    for chunks in [&[3, 2, 1][..], &[1; 6], &[6]] {
        let what = format!("chunks {chunks:?} against [5, 1]");
        assert_close(&what, &run(chunks)?, &expected, 1e-6);
    }
    Ok(())
}

#[test]
fn positions_are_independent_of_the_cache_length() -> TestResult {
    let (prompt, next) = (
        probe("prefill", "layer_3_in")?,
        probe("decode_step_1", "layer_3_in")?,
    );
    let run = |start: usize, gap: usize| -> TestResult<Vec<f32>> {
        let mut runner = Runner::new(&Checkpoint::tiny()?, 6)?;
        runner.forward(&prompt, start)?;
        Ok(runner.forward(&next, start + 5 + gap)?)
    };
    let expected = run(0, 0)?;
    // Attention sees only the differences between positions.
    assert_close("shifted by 7", &run(7, 0)?, &expected, 1e-5);
    assert!(max_abs_diff(&run(0, 7)?, &expected) > 1e-3);
    Ok(())
}
