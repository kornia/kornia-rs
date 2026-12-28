use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde_json::Value;

use super::ops::*;
use super::weights::{Qwen35Weights, WeightsError};
use super::*;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const CONFIG_0_8B: &str = include_str!("../../tests/fixtures/qwen35/config_0.8b.json");
const CONFIG: &str = include_str!("../../tests/fixtures/qwen35/pr2_tiny_config.json");
const MODEL: &[u8] = include_bytes!("../../tests/fixtures/qwen35/pr2_tiny_model.safetensors");
const ORACLE: &str = include_str!("../../tests/fixtures/qwen35/pr2_tiny_oracle.json");
const PREFIX: &str = "model.language_model.layers.3.";
/// Largest accepted difference from the reference activations.
const TOLERANCE: f32 = 2e-6;
const NORMS: [&str; 2] = ["input_layernorm", "post_attention_layernorm"];
const MLP: [&str; 3] = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];

fn full_name(name: &str) -> String {
    format!("{PREFIX}{name}.weight")
}

/// Dtype, shape and bytes of each tensor, to be changed before writing a checkpoint.
#[derive(Clone)]
struct Checkpoint(BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>);

impl Checkpoint {
    fn tiny() -> TestResult<Self> {
        let tensors = SafeTensors::deserialize(MODEL)?.tensors();
        let entry = |(name, t): (String, TensorView)| {
            (name, (t.dtype(), t.shape().to_vec(), t.data().to_vec()))
        };
        Ok(Self(tensors.into_iter().map(entry).collect()))
    }

    fn tensor(&mut self, name: &str) -> TestResult<&mut (Dtype, Vec<usize>, Vec<u8>)> {
        Ok(self.0.get_mut(&full_name(name)).ok_or("tensor")?)
    }

    fn weights(&self) -> TestResult<(tempfile::TempDir, Qwen35Weights)> {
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
fn norms_and_mlp_require_each_tensor() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    for name in NORMS.into_iter().chain(MLP) {
        let mut broken = checkpoint.clone();
        broken.0.remove(&full_name(name)).ok_or("tensor")?;
        let err = load_error(&broken, name)?;
        assert!(
            matches!(&err, DecoderError::Weights(WeightsError::MissingTensor(n)) if *n == full_name(name)),
            "{name}: {err:?}"
        );
    }
    Ok(())
}

#[test]
fn norms_and_mlp_reject_other_shapes() -> TestResult {
    let checkpoint = Checkpoint::tiny()?;
    for name in NORMS.into_iter().chain(MLP) {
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
        let DecoderError::Weights(err) = load_error(&broken, name)? else {
            panic!("{name}")
        };
        assert!(
            matches!(err, WeightsError::UnexpectedShape { .. }),
            "{err:?}"
        );
        let name = full_name(name);
        let expected = format!("tensor `{name}` has shape {changed:?}, expected {original:?}");
        assert_eq!(err.to_string(), expected);
    }
    Ok(())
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
