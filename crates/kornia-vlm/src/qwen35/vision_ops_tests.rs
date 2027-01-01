use std::collections::BTreeMap;
use std::error::Error;

use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use super::decoder_tests::{assert_close, Checkpoint};
use super::ops::*;
use super::vision_ops::*;
use super::weights::{Qwen35Weights, WeightsError};
use super::*;
use crate::hub::HubClient;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const CONFIG_0_8B: &str = include_str!("../../tests/fixtures/qwen35/config_0.8b.json");
const MODEL: &[u8] = include_bytes!("../../tests/fixtures/qwen35/pr3a_tiny_vision.safetensors");
const ORACLE: &str = include_str!("../../tests/fixtures/qwen35/pr3a_tiny_vision_oracle.json");
const PUBLISHED: &str = include_str!("../../tests/fixtures/qwen35/pr3a_08b_vision_oracle.json");
const PATCH_WEIGHT: &str = "model.visual.patch_embed.proj.weight";
/// Tensors of the merger.
const MERGER: [&str; 6] = [
    "norm.weight",
    "norm.bias",
    "linear_fc1.weight",
    "linear_fc1.bias",
    "linear_fc2.weight",
    "linear_fc2.bias",
];
/// Largest accepted difference from the reference; its own activations are off by up to 5e-7.
const TOLERANCE: f32 = 2e-6;

/// Reference values of the operations around the blocks.
#[derive(Deserialize)]
struct Probes {
    patch_embed: Vec<f32>,
    merged: Vec<f32>,
}

fn oracle<T: for<'de> Deserialize<'de>>() -> TestResult<T> {
    Ok(serde_json::from_str(ORACLE)?)
}

fn tiny_config() -> TestResult<VisionConfig> {
    #[derive(Deserialize)]
    struct Config {
        vision_config: VisionConfig,
    }
    Ok(oracle::<Config>()?.vision_config)
}

fn tiny_checkpoint() -> TestResult<Checkpoint> {
    let mut tensors = BTreeMap::new();
    for (name, t) in SafeTensors::deserialize(MODEL)?.tensors() {
        tensors.insert(name, (t.dtype(), t.shape().to_vec(), t.data().to_vec()));
    }
    Ok(Checkpoint(tensors))
}

/// The exactly representable input that the fixture generator uses for pixels.
fn ramp(len: usize) -> Vec<f32> {
    let value = |i: usize| (i * 37 % 256) as f32 / 128.0 - 1.0;
    (0..len).map(value).collect()
}

fn pixels(cfg: &VisionConfig, patches: usize) -> Vec<f32> {
    ramp(patches * cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size)
}

fn load_patch_embed(checkpoint: &Checkpoint) -> TestResult<Result<VisionPatchEmbed, DecoderError>> {
    let (_dir, weights) = checkpoint.weights()?;
    Ok(VisionPatchEmbed::load(&tiny_config()?, &weights))
}

fn load_merger(checkpoint: &Checkpoint) -> TestResult<Result<VisionPatchMerger, DecoderError>> {
    let (_dir, weights) = checkpoint.weights()?;
    Ok(VisionPatchMerger::load(&tiny_config()?, &weights))
}

fn load(checkpoint: &Checkpoint, name: &str) -> TestResult<Result<(), DecoderError>> {
    if name.contains("patch_embed") {
        return Ok(load_patch_embed(checkpoint)?.map(drop));
    }
    Ok(load_merger(checkpoint)?.map(drop))
}

fn assert_invalid_input<T: std::fmt::Debug>(result: Result<T, DecoderError>, reason: &str) {
    match result {
        Err(DecoderError::InvalidInput(got)) => assert!(got.contains(reason), "{got}"),
        other => panic!("expected {reason:?}, got {other:?}"),
    }
}

fn assert_bits(got: &[f32], expected: &[f32]) {
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(got), bits(expected));
}

#[test]
fn layer_norm_matches_reference() -> TestResult {
    #[derive(Deserialize)]
    struct Norm {
        norm_input: Vec<f32>,
        norm_output: Vec<f32>,
    }
    let norm: Norm = oracle()?;
    let (_dir, weights) = tiny_checkpoint()?.weights()?;
    let vector =
        |name: &str| load_f32_1d(&weights, &format!("model.visual.merger.norm.{name}"), 16);
    let mut out = [9.0; 16];
    layer_norm(
        &norm.norm_input,
        &vector("weight")?,
        &vector("bias")?,
        &mut out,
    )?;
    assert_close("layer norm", &out, &norm.norm_output, TOLERANCE);
    Ok(())
}

#[test]
fn layer_norm_centers_scales_and_shifts() -> TestResult {
    // The mean is 5 and the mean squared deviation 1.
    let mut out = [0.0; 2];
    layer_norm(&[4.0, 6.0], &[2.0, 3.0], &[0.5, -1.0], &mut out)?;
    assert_close("layer norm", &out, &[-1.5, 2.0], 2e-6);
    // The variance is the epsilon, which halves the squared scale.
    let half = 0.5f32.sqrt();
    layer_norm(&[1e-3, -1e-3], &[1.0; 2], &[0.0; 2], &mut out)?;
    assert_close("small variance", &out, &[half, -half], 1e-6);
    layer_norm(&[3.0; 2], &[1.0; 2], &[0.25, 0.5], &mut out)?;
    assert_eq!(out, [0.25, 0.5]);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        layer_norm(&[value, 1.0], &[0.0, 1.0], &[0.0; 2], &mut out)?;
        assert!(out.iter().all(|v| v.is_nan()), "{value}: {out:?}");
    }
    Ok(())
}

#[test]
fn layer_norm_of_a_constant_is_the_bias() -> TestResult {
    // The sums of these values round in f32. The small epsilon would amplify an error of the mean.
    for width in [768, 769] {
        for value in [100.1_f32, 1.1] {
            for bias in [vec![0.0; width], ramp(width)] {
                let mut out = vec![9.0; width];
                layer_norm(&vec![value; width], &vec![1.0; width], &bias, &mut out)?;
                assert_close(&format!("{width} x {value}"), &out, &bias, 1e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn layer_norm_rejects_other_lengths() {
    let cases = [
        (0, 0, 0, 0, "norm of an empty slice"),
        (0, 2, 2, 2, "norm of an empty slice"),
        (1, 2, 2, 2, "norm weight has length 2, expected 1"),
        (2, 3, 2, 2, "norm weight has length 3, expected 2"),
        (2, 2, 1, 2, "norm bias has length 1, expected 2"),
        (2, 2, 2, 3, "norm output has length 3, expected 2"),
        (2, 2, 2, 1, "norm output has length 1, expected 2"),
    ];
    for (x, weight, bias, out, reason) in cases {
        let mut out = vec![9.0; out];
        let result = layer_norm(&ramp(x), &ramp(weight), &ramp(bias), &mut out);
        assert_invalid_input(result, reason);
        assert!(out.iter().all(|v| *v == 9.0));
    }
}

#[test]
fn activations_match_reference() -> TestResult {
    #[derive(Deserialize)]
    struct Gelu {
        gelu_input: Vec<f32>,
        gelu_tanh: Vec<f32>,
        gelu_exact: Vec<f32>,
    }
    let gelu: Gelu = oracle()?;
    let map = |f: fn(f32) -> f32| gelu.gelu_input.iter().map(|x| f(*x)).collect::<Vec<_>>();
    assert_close("tanh gelu", &map(gelu_tanh), &gelu.gelu_tanh, 1e-6);
    assert_close("exact gelu", &map(gelu_exact), &gelu.gelu_exact, 1e-6);
    Ok(())
}

#[test]
fn activations_saturate_and_keep_nan() {
    for gelu in [gelu_tanh, gelu_exact] {
        for x in [0.0, 1e10, f32::MAX, f32::INFINITY] {
            assert_eq!(gelu(x), x);
        }
        for x in [-0.0, -1e10, f32::MIN, f32::NEG_INFINITY] {
            assert_eq!(gelu(x), 0.0);
        }
        // Half of the input near zero, down to the smallest subnormal number.
        for x in [1e-30, -1e-30, 1e-40, -1e-40] {
            assert_eq!(gelu(x), x / 2.0);
        }
        assert!(gelu(f32::from_bits(1)) <= f32::from_bits(1));
        assert!(gelu(f32::NAN).is_nan());
    }
}

#[test]
fn exact_gelu_is_precise_for_negative_inputs() {
    // `x` times the standard normal distribution function. `1 + erf` would give 0 for the last two.
    for (x, expected) in [
        (-5.0, -1.4332579e-6),
        (-9.0, -1.0157296e-18),
        (-13.0, -7.952314e-38),
    ] {
        let got = gelu_exact(x);
        assert!((got / expected - 1.0).abs() < 1e-6, "gelu({x}) = {got:e}");
    }
}

#[test]
fn erfc_is_precise_in_both_tails() {
    // Published values of the function, on both sides of the switch between its expansions.
    let cases = [
        (0.0, 1.0),
        (-0.0, 1.0),
        (0.5, 0.4795001221869535),
        (1.0, 0.15729920705028513),
        (1.9999999, 0.004677737047746216),
        (2.0, 0.004677734981047265),
        (3.0, 2.2090496998585438e-05),
        (5.0, 1.5374597944280351e-12),
        (9.0, 4.13703174651381e-37),
        (-0.5, 1.5204998778130465),
        (-3.0, 1.9999779095030015),
        (1e10, 0.0),
        (-1e10, 2.0),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 2.0),
    ];
    for (x, expected) in cases {
        let got = erfc(x);
        assert!(
            (got - expected).abs() <= 1e-9 * expected,
            "erfc({x}) = {got:e}"
        );
    }
    assert!(erfc(f64::NAN).is_nan());
}

#[test]
fn patch_embed_matches_reference() -> TestResult {
    let (cfg, probes) = (tiny_config()?, oracle::<Probes>()?);
    let embed = load_patch_embed(&tiny_checkpoint()?)??;
    let mut pixels = pixels(&cfg, 12);
    let mut out = vec![9.0; 12 * cfg.hidden_size];
    embed.forward(&pixels, &mut out)?;
    assert_close("patch embed", &out, &probes.patch_embed, TOLERANCE);

    let clean = out.clone();
    pixels[12] = f32::NAN;
    embed.forward(&pixels, &mut out)?;
    assert!(out[16..32].iter().all(|v| v.is_nan()));
    assert_bits(&out[..16], &clean[..16]);
    assert_bits(&out[32..], &clean[32..]);
    Ok(())
}

#[test]
fn merger_matches_reference() -> TestResult {
    let probes: Probes = oracle()?;
    let merger = load_merger(&tiny_checkpoint()?)??;
    let mut scratch = MergerScratch::try_new(&merger)?;
    let mut out = vec![9.0; probes.merged.len()];
    // The second run finds the buffers filled by the first.
    for _ in 0..2 {
        merger.forward(&probes.patch_embed, &mut scratch, &mut out)?;
        assert_close("merger", &out, &probes.merged, TOLERANCE);
    }

    let (mut hidden, clean) = (probes.patch_embed, out.clone());
    hidden[64] = f32::INFINITY;
    merger.forward(&hidden, &mut scratch, &mut out)?;
    assert!(out[8..16].iter().all(|v| v.is_nan()));
    assert_bits(&out[..8], &clean[..8]);
    assert_bits(&out[16..], &clean[16..]);
    Ok(())
}

#[test]
fn forward_rejects_other_lengths() -> TestResult {
    let checkpoint = tiny_checkpoint()?;
    let embed = load_patch_embed(&checkpoint)??;
    for (pixels, out, reason) in [
        (0, 0, "whole patches"),
        (13, 16, "whole patches"),
        (24, 16, "patch embeddings has length 16, expected 32"),
        (12, 32, "patch embeddings has length 32, expected 16"),
    ] {
        let mut out = vec![9.0; out];
        assert_invalid_input(embed.forward(&ramp(pixels), &mut out), reason);
        assert!(out.iter().all(|v| *v == 9.0));
    }

    let merger = load_merger(&checkpoint)??;
    let mut scratch = MergerScratch::try_new(&merger)?;
    merger.forward(&ramp(64), &mut scratch, &mut [0.0; 8])?;
    let before = format!("{scratch:?}");
    for (hidden, out, reason) in [
        (0, 0, "whole blocks"),
        (16, 8, "whole blocks"),
        (65, 8, "whole blocks"),
        (128, 8, "merged tokens has length 8, expected 16"),
        (64, 16, "merged tokens has length 16, expected 8"),
    ] {
        let mut out = vec![9.0; out];
        let result = merger.forward(&ramp(hidden), &mut scratch, &mut out);
        assert_invalid_input(result, reason);
        assert!(out.iter().all(|v| *v == 9.0));
        assert_eq!(format!("{scratch:?}"), before);
    }

    // A merger of single patches, whose buffers are smaller.
    let mut cfg = tiny_config()?;
    let mut narrow = checkpoint.clone();
    cfg.spatial_merge_size = 1;
    for (name, shape) in [("fc1.weight", vec![16, 16]), ("fc2.weight", vec![8, 16])] {
        let len = shape.iter().product::<usize>() * 2;
        let tensor = (Dtype::BF16, shape, vec![0; len]);
        narrow
            .0
            .insert(format!("model.visual.merger.linear_{name}"), tensor);
    }
    let bias = (Dtype::BF16, vec![16], vec![0; 32]);
    narrow
        .0
        .insert("model.visual.merger.linear_fc1.bias".into(), bias);
    let (_dir, weights) = narrow.weights()?;
    let other = VisionPatchMerger::load(&cfg, &weights)?;
    let mut scratch = MergerScratch::try_new(&other)?;
    let before = format!("{scratch:?}");
    let mut out = [9.0; 8];
    let result = merger.forward(&ramp(64), &mut scratch, &mut out);
    assert_invalid_input(result, "merger buffer has length 16, expected 64");
    assert_eq!(out, [9.0; 8]);
    assert_eq!(format!("{scratch:?}"), before);
    Ok(())
}

#[test]
fn loading_checks_every_tensor() -> TestResult {
    let checkpoint = tiny_checkpoint()?;
    let merger = MERGER.map(|name| format!("model.visual.merger.{name}"));
    let patch = [
        PATCH_WEIGHT.to_string(),
        "model.visual.patch_embed.proj.bias".into(),
    ];
    for name in merger.into_iter().chain(patch) {
        load(&checkpoint, &name)??;
        let (_, shape, data) = checkpoint.0[&name].clone();

        let mut broken = checkpoint.clone();
        broken.0.remove(&name);
        let err = load(&broken, &name)?.unwrap_err();
        assert!(
            matches!(&err, DecoderError::Weights(WeightsError::MissingTensor(n)) if *n == name),
            "{err:?}"
        );

        // As many bytes, in a dtype that no weight can have.
        broken
            .0
            .insert(name.clone(), (Dtype::F16, shape.clone(), data.clone()));
        let err = load(&broken, &name)?.unwrap_err();
        assert!(
            matches!(&err, DecoderError::Weights(WeightsError::InvalidDType { name: n, .. }) if *n == name),
            "{err:?}"
        );

        let mut shapes = vec![[&[1], &shape[..]].concat()];
        let len: usize = shape.iter().product();
        if shape.len() > 1 {
            shapes.push(vec![len]);
        }
        if shape.len() == 2 && shape[0] != shape[1] {
            shapes.push(vec![shape[1], shape[0]]);
        }
        if name == PATCH_WEIGHT {
            assert_eq!(shape, [16, 1, 3, 2, 2]);
            // Flattened, or with two axes exchanged: always as many elements.
            shapes.push(vec![16, 12]);
            for (a, b) in [
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
            ] {
                let mut swapped = shape.clone();
                swapped.swap(a, b);
                shapes.push(swapped);
            }
        }
        for wrong in shapes {
            broken
                .0
                .insert(name.clone(), (Dtype::BF16, wrong.clone(), data.clone()));
            let err = load(&broken, &name)?.unwrap_err();
            let DecoderError::Weights(WeightsError::UnexpectedShape { expected, got, .. }) = err
            else {
                panic!("{name}: {err:?}")
            };
            assert_eq!((expected, got), (shape.clone(), wrong));
        }
    }
    Ok(())
}

#[test]
fn loading_rejects_impossible_sizes() -> TestResult {
    let (_dir, weights) = tiny_checkpoint()?.weights()?;
    type Edit = fn(&mut VisionConfig);
    let edits: [(Edit, &str); 5] = [
        (|c| c.hidden_size = 0, "empty shape"),
        (|c| c.in_channels = 0, "empty shape"),
        (|c| c.spatial_merge_size = 0, "empty shape"),
        (|c| c.spatial_merge_size = 1 << 32, "too large"),
        (|c| c.spatial_merge_size = 1 << 31, "too large"),
    ];
    for (edit, reason) in edits {
        let mut cfg = tiny_config()?;
        edit(&mut cfg);
        let results = [
            VisionPatchEmbed::load(&cfg, &weights).map(drop),
            VisionPatchMerger::load(&cfg, &weights).map(drop),
        ];
        let rejects = |r: &Result<(), DecoderError>| matches!(r, Err(DecoderError::Config(Qwen35Error::InvalidConfig(s))) if s.contains(reason));
        assert!(results.iter().any(rejects), "{reason}: {results:?}");
    }
    Ok(())
}

/// Keeps the values that the fixture stores.
fn sampled(values: &[f32], step: usize) -> Vec<f32> {
    values.iter().copied().step_by(step).collect()
}

#[test]
#[ignore = "downloads the 1.7 GB Qwen/Qwen3.5-0.8B checkpoint unless it is cached"]
fn published_vision_ops_match_the_reference() -> TestResult {
    #[derive(Deserialize)]
    struct Header {
        revision: String,
        patches: usize,
        step: usize,
    }
    let probes: Probes = serde_json::from_str(PUBLISHED)?;
    let header: Header = serde_json::from_str(PUBLISHED)?;
    let cfg = Qwen35Config::from_json_str(CONFIG_0_8B)?.vision_config;
    let client = HubClient::new()?;
    let weights = Qwen35Weights::from_hub(&client, "Qwen/Qwen3.5-0.8B", Some(&header.revision))?;

    let mut hidden = vec![0.0; header.patches * cfg.hidden_size];
    let pixels = pixels(&cfg, header.patches);
    VisionPatchEmbed::load(&cfg, &weights)?.forward(&pixels, &mut hidden)?;
    let got = sampled(&hidden, header.step);
    assert_close("patch embed", &got, &probes.patch_embed, 5e-6);

    let merger = VisionPatchMerger::load(&cfg, &weights)?;
    let mut merged = vec![0.0; header.patches / 4 * cfg.out_hidden_size];
    merger.forward(&hidden, &mut MergerScratch::try_new(&merger)?, &mut merged)?;
    let got = sampled(&merged, header.step);
    assert_close("merged", &got, &probes.merged, 2e-5);
    Ok(())
}
