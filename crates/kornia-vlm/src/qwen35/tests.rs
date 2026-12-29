use std::cell::RefCell;
use std::error::Error;
use std::fs;

use hf_hub::{HFClientSync, HFError};
use safetensors::{Dtype, SafeTensorError};
use serde_json::{json, Value};

use super::ops::{DecoderError, TextRope};
use super::tokenizer::json;
use super::weights::{Qwen35Weights, WeightsError};
use super::*;
use crate::hub::{HubClient, HubError};

type TestResult = Result<(), Box<dyn Error>>;
/// Name and accessor of a dimension of `T`.
type Dimension<T> = (&'static str, fn(&mut T) -> &mut usize);

const CONFIG_0_8B: &str = include_str!("../../tests/fixtures/qwen35/config_0.8b.json");
const CONFIG_2B: &str = include_str!("../../tests/fixtures/qwen35/config_2b.json");
const CONFIG_9B: &str = include_str!("../../tests/fixtures/qwen35/config_9b.json");
const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

#[test]
fn config_reads_the_published_sizes() -> TestResult {
    use LayerType::{FullAttention, LinearAttention};

    let small = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    let medium = Qwen35Config::from_json_str(CONFIG_2B)?;
    let large = Qwen35Config::from_json_str(CONFIG_9B)?;

    for config in [&small, &medium, &large] {
        let text = &config.text_config;
        for (i, layer) in text.layer_types.iter().enumerate() {
            let expected = if i % 4 == 3 {
                FullAttention
            } else {
                LinearAttention
            };
            assert_eq!(*layer, expected, "layer {i}");
        }
        assert_eq!((text.head_dim, text.vocab_size), (256, 248320));
        assert_eq!(
            (text.linear_num_key_heads, text.linear_key_head_dim),
            (16, 128)
        );
        assert_eq!(text.linear_value_head_dim, 128);
        assert_eq!(
            (text.linear_conv_kernel_dim, text.max_position_embeddings),
            (4, 262144)
        );
        assert_eq!(text.eos_token_id, 248044);
        assert_eq!(text.rms_norm_eps, 1e-6);
        let rope = &text.rope_parameters;
        assert_eq!(rope.mrope_section, [11, 11, 10]);
        assert_eq!((rope.rope_theta, rope.partial_rotary_factor), (1e7, 0.25));
        assert!(rope.mrope_interleaved);
        assert_eq!(
            (config.image_token_id, config.video_token_id),
            (248056, 248057)
        );
        assert_eq!(
            (config.vision_start_token_id, config.vision_end_token_id),
            (248053, 248054)
        );
        let vision = &config.vision_config;
        assert_eq!((vision.in_channels, vision.patch_size), (3, 16));
        assert_eq!(
            (vision.temporal_patch_size, vision.spatial_merge_size),
            (2, 2)
        );
        assert_eq!(vision.num_position_embeddings, 2304);
    }

    let dims = |c: &Qwen35Config| {
        let (t, v) = (&c.text_config, &c.vision_config);
        let text = [
            t.layer_types.len(),
            t.hidden_size,
            t.intermediate_size,
            t.num_attention_heads,
            t.num_key_value_heads,
            t.linear_num_value_heads,
        ];
        let vision = [
            v.depth,
            v.hidden_size,
            v.intermediate_size,
            v.num_heads,
            v.out_hidden_size,
        ];
        (text, vision, c.tie_word_embeddings)
    };
    let expected = ([24, 1024, 3584, 8, 2, 16], [12, 768, 3072, 12, 1024], true);
    assert_eq!(dims(&small), expected);
    let expected = ([24, 2048, 6144, 8, 2, 16], [24, 1024, 4096, 16, 2048], true);
    assert_eq!(dims(&medium), expected);
    let expected = (
        [32, 4096, 12288, 16, 4, 32],
        [27, 1152, 4304, 16, 4096],
        false,
    );
    assert_eq!(dims(&large), expected);
    Ok(())
}

#[test]
fn weight_tying_follows_the_top_level_flag() -> TestResult {
    let mut config: Value = serde_json::from_str(CONFIG_0_8B)?;
    assert_eq!(config["text_config"]["tie_word_embeddings"], json!(true));
    config["tie_word_embeddings"] = json!(false);
    assert!(!Qwen35Config::from_json_str(&config.to_string())?.tie_word_embeddings);

    config["tie_word_embeddings"] = json!(true);
    config["text_config"]["tie_word_embeddings"] = json!(false);
    assert!(Qwen35Config::from_json_str(&config.to_string())?.tie_word_embeddings);

    config["text_config"]["tie_word_embeddings"] = json!(true);
    config
        .as_object_mut()
        .ok_or("object")?
        .remove("tie_word_embeddings");
    assert!(!Qwen35Config::from_json_str(&config.to_string())?.tie_word_embeddings);
    Ok(())
}

#[test]
fn config_accepts_supported_variants() -> TestResult {
    for (pointer, value) in [
        ("/text_config/linear_num_value_heads", json!(32)),
        ("/text_config/linear_num_value_heads", json!(48)),
        ("/vision_config/model_type", json!("qwen3_5_vision")),
        ("/transformers_version", json!({"unknown": "metadata"})),
    ] {
        let mut config: Value = serde_json::from_str(CONFIG_0_8B)?;
        *config.pointer_mut(pointer).ok_or(pointer)? = value;
        Qwen35Config::from_json_str(&config.to_string()).map_err(|e| format!("{pointer}: {e}"))?;
    }
    Ok(())
}

#[test]
fn other_model_types_are_rejected_before_their_fields() {
    let result = Qwen35Config::from_json_str(r#"{"model_type": "qwen3_5_moe"}"#);
    assert!(
        matches!(&result, Err(Qwen35Error::InvalidConfig(reason)) if reason.contains("qwen3_5_moe")),
        "{result:?}"
    );
}

#[test]
fn validate_rejects_a_directly_deserialized_model_type() -> TestResult {
    let mut json: Value = serde_json::from_str(CONFIG_0_8B)?;
    json["model_type"] = json!("qwen3_vl");
    let config: Qwen35Config = serde_json::from_str(&json.to_string())?;
    let result = config.validate();
    assert!(
        matches!(&result, Err(Qwen35Error::InvalidConfig(reason)) if reason.contains("qwen3_vl")),
        "{result:?}"
    );
    Ok(())
}

#[test]
fn config_rejects_each_broken_invariant() -> TestResult {
    let cases = [
        ("/model_type", json!("qwen3_vl"), "model_type"),
        (
            "/text_config/model_type",
            json!("qwen3_5_moe_text"),
            "text model_type",
        ),
        (
            "/vision_config/model_type",
            json!("qwen3_5_moe"),
            "vision model_type",
        ),
        (
            "/text_config/rope_parameters/rope_type",
            json!("yarn"),
            "rope_type",
        ),
        (
            "/text_config/rope_parameters/mrope_interleaved",
            json!(false),
            "mrope_interleaved",
        ),
        ("/text_config/hidden_act", json!("gelu"), "text hidden_act"),
        (
            "/vision_config/hidden_act",
            json!("silu"),
            "vision hidden_act",
        ),
        ("/text_config/attention_bias", json!(true), "attention_bias"),
        (
            "/vision_config/deepstack_visual_indexes",
            json!([5, 11]),
            "deepstack_visual_indexes",
        ),
        (
            "/text_config/linear_num_value_heads",
            json!(24),
            "linear_num_key_heads",
        ),
        (
            "/text_config/linear_num_value_heads",
            json!(8),
            "linear_num_key_heads",
        ),
        ("/text_config/num_hidden_layers", json!(23), "layer_types"),
        (
            "/text_config/num_key_value_heads",
            json!(3),
            "num_key_value_heads",
        ),
        (
            "/text_config/rope_parameters/partial_rotary_factor",
            json!(0.0),
            "(0, 1]",
        ),
        (
            "/text_config/rope_parameters/partial_rotary_factor",
            json!(1.5),
            "(0, 1]",
        ),
        (
            "/text_config/rope_parameters/mrope_section",
            json!([11, 11, 11]),
            "mrope_section",
        ),
        (
            "/text_config/rope_parameters/mrope_section",
            json!([usize::MAX, usize::MAX, 2]),
            "mrope_section",
        ),
        (
            "/text_config/rope_parameters/rope_theta",
            json!(0),
            "rope_theta",
        ),
        ("/text_config/rms_norm_eps", json!(-1e-6), "rms_norm_eps"),
        ("/vision_config/num_heads", json!(7), "num_heads"),
        (
            "/vision_config/num_position_embeddings",
            json!(2305),
            "square",
        ),
        (
            "/vision_config/out_hidden_size",
            json!(2048),
            "out_hidden_size",
        ),
    ];
    for (pointer, value, expected) in cases {
        let mut config: Value = serde_json::from_str(CONFIG_0_8B)?;
        *config.pointer_mut(pointer).ok_or(pointer)? = value;
        match Qwen35Config::from_json_str(&config.to_string()) {
            Err(Qwen35Error::InvalidConfig(reason)) => {
                assert!(reason.contains(expected), "{pointer}: {reason}")
            }
            other => panic!("{pointer}: {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn validate_rejects_each_zero_dimension() -> TestResult {
    let text: [Dimension<TextConfig>; 13] = [
        ("hidden_size", |t| &mut t.hidden_size),
        ("intermediate_size", |t| &mut t.intermediate_size),
        ("num_hidden_layers", |t| &mut t.num_hidden_layers),
        ("num_attention_heads", |t| &mut t.num_attention_heads),
        ("num_key_value_heads", |t| &mut t.num_key_value_heads),
        ("head_dim", |t| &mut t.head_dim),
        ("linear_conv_kernel_dim", |t| &mut t.linear_conv_kernel_dim),
        ("linear_num_key_heads", |t| &mut t.linear_num_key_heads),
        ("linear_key_head_dim", |t| &mut t.linear_key_head_dim),
        ("linear_num_value_heads", |t| &mut t.linear_num_value_heads),
        ("linear_value_head_dim", |t| &mut t.linear_value_head_dim),
        ("vocab_size", |t| &mut t.vocab_size),
        ("max_position_embeddings", |t| {
            &mut t.max_position_embeddings
        }),
    ];
    let vision: [Dimension<VisionConfig>; 10] = [
        ("depth", |v| &mut v.depth),
        ("hidden_size", |v| &mut v.hidden_size),
        ("intermediate_size", |v| &mut v.intermediate_size),
        ("num_heads", |v| &mut v.num_heads),
        ("in_channels", |v| &mut v.in_channels),
        ("patch_size", |v| &mut v.patch_size),
        ("temporal_patch_size", |v| &mut v.temporal_patch_size),
        ("spatial_merge_size", |v| &mut v.spatial_merge_size),
        ("num_position_embeddings", |v| {
            &mut v.num_position_embeddings
        }),
        ("out_hidden_size", |v| &mut v.out_hidden_size),
    ];
    let valid = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    let mut broken = Vec::new();
    for (field, dim) in text {
        let mut config = valid.clone();
        *dim(&mut config.text_config) = 0;
        broken.push((format!("text {field}"), config));
    }
    for (field, dim) in vision {
        let mut config = valid.clone();
        *dim(&mut config.vision_config) = 0;
        broken.push((format!("vision {field}"), config));
    }
    for (field, config) in broken {
        let result = config.validate();
        assert!(
            matches!(&result, Err(Qwen35Error::InvalidConfig(reason)) if reason.contains("nonzero")),
            "{field}: {result:?}"
        );
    }
    Ok(())
}

#[test]
fn validate_rejects_floats_outside_the_f32_range() -> TestResult {
    let config = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    // The last two are positive and finite, but infinite and zero as f32.
    for value in [f64::INFINITY, f64::NAN, 1e39, 1e-46] {
        let mut theta = config.clone();
        theta.text_config.rope_parameters.rope_theta = value;
        let mut eps = config.clone();
        eps.text_config.rms_norm_eps = value;
        for (broken, expected) in [(theta, "rope_theta"), (eps, "rms_norm_eps")] {
            let err = broken.validate().unwrap_err().to_string();
            assert!(err.contains(expected), "{value}: {err}");
        }
    }
    Ok(())
}

#[test]
fn validate_requires_a_rotated_pair() -> TestResult {
    let mut config = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    let head_dim = config.text_config.head_dim as f64;
    let rope = &mut config.text_config.rope_parameters;
    rope.partial_rotary_factor = 1e-10;
    rope.mrope_section = [0, 0, 0];
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("at least one pair"), "{err}");

    let rope = &mut config.text_config.rope_parameters;
    rope.partial_rotary_factor = 2.0 / head_dim;
    rope.mrope_section = [1, 0, 0];
    config.validate()?;
    Ok(())
}

#[test]
fn head_dim_is_bounded() -> TestResult {
    let valid = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    assert_eq!(
        valid.text_config.rope_parameters.partial_rotary_factor,
        0.25
    );
    // The sections always cover the rotated quarter, so that only the bound can reject a size.
    let with_head_dim = |head_dim: usize| {
        let (pairs, side) = (head_dim / 8, head_dim / 32);
        let mut config = valid.clone();
        config.text_config.head_dim = head_dim;
        config.text_config.rope_parameters.mrope_section = [pairs - 2 * side, side, side];
        config
    };
    let largest = with_head_dim(65536);
    largest.validate()?;
    TextRope::new(&largest.text_config)?;
    // The frequencies of the last one would not fit in the address space.
    for head_dim in [65537, 1 << 62] {
        let config = with_head_dim(head_dim);
        let expected = "head_dim must be at most 65536";
        let result = config.validate();
        assert!(
            matches!(&result, Err(Qwen35Error::InvalidConfig(reason)) if reason == expected),
            "{head_dim}: {result:?}"
        );
        let result = TextRope::new(&config.text_config);
        assert!(
            matches!(&result, Err(DecoderError::Config(Qwen35Error::InvalidConfig(reason))) if reason == expected),
            "{head_dim}: {result:?}"
        );
    }
    Ok(())
}

#[test]
fn config_rejects_token_ids_outside_the_vocabulary() -> TestResult {
    let config: Value = serde_json::from_str(CONFIG_0_8B)?;
    let vocab_size = Qwen35Config::from_json_str(CONFIG_0_8B)?
        .text_config
        .vocab_size;
    for pointer in [
        "/text_config/eos_token_id",
        "/image_token_id",
        "/video_token_id",
        "/vision_start_token_id",
        "/vision_end_token_id",
    ] {
        let mut config = config.clone();
        *config.pointer_mut(pointer).ok_or(pointer)? = json!(vocab_size - 1);
        Qwen35Config::from_json_str(&config.to_string())?;
        *config.pointer_mut(pointer).ok_or(pointer)? = json!(vocab_size);
        let err = Qwen35Config::from_json_str(&config.to_string()).unwrap_err();
        assert!(err.to_string().contains("vocab_size"), "{pointer}: {err}");
    }
    Ok(())
}

#[test]
fn config_rejects_wrong_json_and_missing_files() -> TestResult {
    let mut config: Value = serde_json::from_str(CONFIG_0_8B)?;
    config["text_config"]["layer_types"][0] = json!("sliding_attention");
    for json in ["{}", "not json", &config.to_string()] {
        let result = Qwen35Config::from_json_str(json);
        assert!(matches!(result, Err(Qwen35Error::Json(_))), "{result:?}");
    }

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("config.json");
    let err = Qwen35Config::from_file(&path).unwrap_err();
    assert!(err.to_string().contains("config.json"), "{err}");
    fs::write(&path, CONFIG_2B)?;
    assert_eq!(
        Qwen35Config::from_file(&path)?.text_config.hidden_size,
        2048
    );
    Ok(())
}

/// Weights file with `header` and `data`.
fn shard(header: &Value, data: &[u8]) -> Vec<u8> {
    let header = header.to_string();
    let len = (header.len() as u64).to_le_bytes();
    [&len[..], header.as_bytes(), data].concat()
}

fn tensor(dtype: &str, shape: &[usize], start: usize, end: usize) -> Value {
    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]})
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn single_file(bytes: &[u8]) -> std::io::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(SINGLE), bytes)?;
    Ok(dir)
}

fn write_index(dir: &Path, weight_map: Value) -> std::io::Result<()> {
    let index = json!({"metadata": {}, "weight_map": weight_map});
    fs::write(dir.join(INDEX), index.to_string())
}

#[test]
fn single_file_converts_bf16_and_f32_exactly() -> TestResult {
    let bf16: [u16; 7] = [0x3f80, 0xc020, 0x0000, 0x8000, 0x7f80, 0x0001, 0x7fc1];
    let header = json!({
        "__metadata__": {"format": "pt"},
        "b": tensor("F32", &[2], 14, 22),
        "a": tensor("BF16", &[7, 1], 0, 14),
        "scalar": tensor("F32", &[], 22, 26),
        "empty": tensor("F32", &[0, 4], 26, 26),
        "mtp.norm.weight": tensor("I32", &[1], 26, 30),
    });
    let mut data: Vec<u8> = bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    data.extend(f32_bytes(&[0.1, -3.5, 6.0]));
    data.extend(7i32.to_le_bytes());
    let dir = single_file(&shard(&header, &data))?;
    let weights = Qwen35Weights::from_dir(dir.path())?;

    assert_eq!(weights.len(), 5);
    assert_eq!(
        weights.tensor_names().collect::<Vec<_>>(),
        ["a", "b", "empty", "mtp.norm.weight", "scalar"]
    );
    assert!(weights.has_mtp());
    let info = weights.tensor_info("a").ok_or("a")?;
    assert_eq!(
        (info.dtype, &info.shape[..], info.num_bytes),
        (Dtype::BF16, &[7, 1][..], 14)
    );
    assert!(weights.tensor_info("c").is_none());

    let mut a = [0.0; 7];
    weights.read_f32_into("a", &mut a)?;
    // One, a negative, both zeros, infinity, a subnormal and a NaN payload.
    let expected = [
        0x3f80_0000,
        0xc020_0000,
        0x0000_0000,
        0x8000_0000,
        0x7f80_0000,
        0x0001_0000,
        0x7fc1_0000,
    ];
    assert_eq!(a.map(f32::to_bits), expected);
    let mut b = [0.0; 2];
    weights.read_f32_into("b", &mut b)?;
    assert_eq!(b, [0.1, -3.5]);
    let mut scalar = [0.0];
    weights.read_f32_into("scalar", &mut scalar)?;
    assert_eq!(scalar, [6.0]);
    weights.read_f32_into("empty", &mut [])?;
    let mut raw = [0; 14];
    weights.read_bytes_into("a", &mut raw)?;
    assert_eq!(raw, data[..14]);
    Ok(())
}

#[test]
fn reads_reject_bad_requests_without_writing() -> TestResult {
    let header = json!({"a": tensor("BF16", &[2], 0, 4), "mtp": tensor("F16", &[2], 4, 8)});
    let dir = single_file(&shard(&header, &[1; 8]))?;
    let weights = Qwen35Weights::from_dir(dir.path())?;
    assert!(!weights.has_mtp());

    for len in [0, 1, 3] {
        let mut dst = vec![9.0; len];
        assert!(matches!(
            weights.read_f32_into("a", &mut dst),
            Err(WeightsError::ShapeMismatch { name, expected: 2, got }) if name == "a" && got == len
        ));
        assert!(dst.iter().all(|v| *v == 9.0));
    }
    let mut bytes = [9; 5];
    let err = weights.read_bytes_into("a", &mut bytes).unwrap_err();
    assert_eq!(
        err.to_string(),
        "tensor `a` has length 4, destination has 5"
    );
    assert_eq!(bytes, [9; 5]);
    let err = weights.read_f32_into("mtp", &mut [0.0; 2]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "cannot read tensor `mtp` of dtype F16 as f32"
    );
    for result in [
        weights.read_f32_into("missing", &mut []),
        weights.read_bytes_into("missing", &mut []),
    ] {
        assert!(matches!(result, Err(WeightsError::MissingTensor(name)) if name == "missing"));
    }
    Ok(())
}

#[test]
fn conversion_crosses_chunk_boundaries() -> TestResult {
    // Neither length is a multiple of the conversion buffer.
    let bf16: Vec<u16> = (0..20_001u32).map(|i| (i % 0x7f80) as u16).collect();
    let floats: Vec<f32> = (0..10_001).map(|i| i as f32 * 0.37).collect();
    let mut data: Vec<u8> = bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let split = data.len();
    data.extend(f32_bytes(&floats));
    let header = json!({
        "half": tensor("BF16", &[bf16.len()], 0, split),
        "full": tensor("F32", &[floats.len()], split, data.len()),
    });
    let dir = single_file(&shard(&header, &data))?;
    let weights = Qwen35Weights::from_dir(dir.path())?;

    let mut half = vec![0.0; bf16.len()];
    weights.read_f32_into("half", &mut half)?;
    assert!(half
        .iter()
        .zip(&bf16)
        .all(|(f, b)| f.to_bits() == u32::from(*b) << 16));
    let mut full = vec![0.0; floats.len()];
    weights.read_f32_into("full", &mut full)?;
    assert_eq!(full, floats);
    Ok(())
}

#[test]
fn reads_fail_on_a_file_that_shrank_after_indexing() -> TestResult {
    // Longer than the conversion buffer, so that the first chunk is still complete.
    let len = 10_000;
    for (dtype, size) in [("BF16", 2), ("F32", 4)] {
        let header = json!({"a": tensor(dtype, &[len], 0, len * size)});
        let dir = single_file(&shard(&header, &vec![0; len * size]))?;
        let weights = Qwen35Weights::from_dir(dir.path())?;
        let file = fs::File::options()
            .write(true)
            .open(dir.path().join(SINGLE))?;
        file.set_len(file.metadata()?.len() - 1)?;

        let mut results = vec![weights.read_f32_into("a", &mut vec![0.0; len])];
        if dtype == "BF16" {
            results.push(weights.read_bf16_into("a", &mut vec![0; len]));
        }
        for result in results {
            assert!(
                matches!(result, Err(WeightsError::Io { .. })),
                "{dtype}: {result:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn index_resolves_tensors_across_shards() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (one, two) = (
        "model-00001-of-00002.safetensors",
        "sub/model-00002-of-00002.safetensors",
    );
    fs::create_dir(dir.path().join("sub"))?;
    let header = json!({"a": tensor("F32", &[1], 0, 4), "both": tensor("F32", &[1], 4, 8)});
    let file = shard(&header, &f32_bytes(&[1.0, 2.0]));
    fs::write(dir.path().join(one), file)?;
    let header = json!({
        "both": tensor("F32", &[1], 0, 4),
        "extra": tensor("F32", &[1], 4, 8),
        "unlisted": tensor("F32", &[1], 8, 12),
    });
    let file = shard(&header, &f32_bytes(&[3.0, 4.0, 5.0]));
    fs::write(dir.path().join(two), file)?;
    // An index takes precedence over a single file.
    fs::write(dir.path().join(SINGLE), b"unused")?;

    // `a` and `extra` make both shards open, so the index alone picks the copy of `both`,
    // whether the other copy is read before or after it. It also leaves out `unlisted`.
    for (file, expected) in [(one, 2.0), (two, 3.0)] {
        write_index(dir.path(), json!({"a": one, "both": file, "extra": two}))?;
        let weights = Qwen35Weights::from_dir(dir.path())?;
        let names: Vec<_> = weights.tensor_names().collect();
        assert_eq!(names, ["a", "both", "extra"]);
        let mut value = [0.0];
        weights.read_f32_into("both", &mut value)?;
        assert_eq!(value, [expected]);
    }

    write_index(dir.path(), json!({"a": one, "c": two}))?;
    let result = Qwen35Weights::from_dir(dir.path());
    assert!(matches!(result, Err(WeightsError::MissingTensor(name)) if name == "c"));
    write_index(dir.path(), json!({"a": "absent.safetensors"}))?;
    let result = Qwen35Weights::from_dir(dir.path());
    assert!(
        matches!(result, Err(WeightsError::Io { path, .. }) if path.ends_with("absent.safetensors"))
    );
    fs::write(dir.path().join(INDEX), "{}")?;
    let result = Qwen35Weights::from_dir(dir.path());
    assert!(matches!(result, Err(WeightsError::Json(_))));
    Ok(())
}

#[test]
fn index_cannot_leave_the_model_directory() -> TestResult {
    let root = tempfile::tempdir()?;
    let dir = root.path().join("model");
    fs::create_dir(&dir)?;
    let file = shard(&json!({"a": tensor("U8", &[1], 0, 1)}), &[0]);
    let outside = root.path().join("outside.safetensors");
    fs::write(&outside, &file)?;
    fs::write(dir.join("inside.safetensors"), &file)?;

    let absolute = outside.to_str().ok_or("path")?;
    for path in [
        "../outside.safetensors",
        "x/../../outside.safetensors",
        "..",
        "./inside.safetensors",
        "x//inside.safetensors",
        "",
        absolute,
        r"..\outside.safetensors",
        r"\\host\share\outside.safetensors",
        "C:/outside.safetensors",
        "C:outside.safetensors",
        "inside.safetensors\0",
    ] {
        // A bad path is found before any shard is opened.
        write_index(&dir, json!({"a": path, "b": "absent.safetensors"}))?;
        let result = Qwen35Weights::from_dir(&dir);
        assert!(
            matches!(&result, Err(WeightsError::InvalidShardPath(p)) if p == path),
            "{path}: {result:?}"
        );
    }
    write_index(&dir, json!({"a": "inside.safetensors"}))?;
    assert_eq!(Qwen35Weights::from_dir(&dir)?.len(), 1);
    Ok(())
}

#[test]
fn corrupt_files_are_rejected() -> TestResult {
    use SafeTensorError as E;

    const MAX_HEADER_LEN: u64 = 100_000_000;
    let valid = shard(&json!({"a": tensor("F32", &[2], 0, 8)}), &[0; 8]);
    let header = |tensor: Value| shard(&json!({"a": tensor}), &[0; 8]);
    let huge = |len: u64| [&len.to_le_bytes()[..], b"{}"].concat();
    let is_json = |e: &E| matches!(e, E::InvalidHeaderDeserialization(_));
    let is_size = |e: &E| matches!(e, E::MetadataIncompleteBuffer);
    let is_large = |e: &E| matches!(e, E::HeaderTooLarge);
    let is_small = |e: &E| matches!(e, E::HeaderTooSmall);
    let is_len = |e: &E| matches!(e, E::InvalidHeaderLength);
    type Check<'a> = &'a dyn Fn(&E) -> bool;
    let cases: [(&str, Vec<u8>, Check); 13] = [
        ("empty file", vec![], &is_small),
        ("truncated length", vec![0; 7], &is_small),
        ("truncated header", valid[..20].to_vec(), &is_len),
        (
            "truncated data",
            valid[..valid.len() - 1].to_vec(),
            &is_size,
        ),
        ("trailing data", [&valid[..], &[0]].concat(), &is_size),
        ("header over the limit", huge(MAX_HEADER_LEN + 1), &is_large),
        ("header length overflow", huge(u64::MAX), &is_large),
        ("header longer than file", huge(MAX_HEADER_LEN), &is_len),
        ("not a JSON object", shard(&json!("x"), &[]), &is_json),
        (
            "shape and bytes disagree",
            header(tensor("F32", &[3], 0, 8)),
            &is_json,
        ),
        (
            "gap before the data",
            header(tensor("F32", &[1], 4, 8)),
            &is_json,
        ),
        (
            "reversed range",
            header(tensor("F32", &[1], 8, 4)),
            &is_json,
        ),
        (
            "shape overflow",
            header(tensor("F32", &[usize::MAX, 2], 0, 8)),
            &is_json,
        ),
    ];
    for (name, bytes, expected) in cases {
        let dir = single_file(&bytes)?;
        match Qwen35Weights::from_dir(dir.path()) {
            Err(WeightsError::SafeTensors { path, source }) => {
                assert!(path.ends_with(SINGLE), "{name}");
                assert!(expected(&source), "{name}: {source:?}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    let dir = tempfile::tempdir()?;
    let result = Qwen35Weights::from_dir(dir.path());
    assert!(matches!(result, Err(WeightsError::Io { path, .. }) if path.ends_with(SINGLE)));
    Ok(())
}

#[test]
fn checkpoints_without_tensors_are_rejected() -> TestResult {
    let expect_empty = |dir: &Path, file: &str| {
        let result = Qwen35Weights::from_dir(dir);
        assert!(
            matches!(&result, Err(WeightsError::EmptyCheckpoint(f)) if *f == file),
            "{result:?}"
        );
    };
    for header in [json!({}), json!({"__metadata__": {"format": "pt"}})] {
        expect_empty(single_file(&shard(&header, &[]))?.path(), SINGLE);
    }
    // An empty index does not fall back to a valid single file.
    let dir = single_file(&shard(&json!({"a": tensor("U8", &[1], 0, 1)}), &[0]))?;
    write_index(dir.path(), json!({}))?;
    expect_empty(dir.path(), INDEX);
    Ok(())
}

/// Hub error for a file that the repository does not have.
fn entry_not_found(file: &str) -> HubError {
    HubError::new(HFError::EntryNotFound {
        path: file.to_string(),
        repo_id: "owner/name".to_string(),
        context: None,
    })
}

/// Hub error other than a missing file.
fn unreachable(file: &str) -> HubError {
    HubError::new(HFError::Io(std::io::Error::other(file.to_string())))
}

#[test]
fn hub_falls_back_to_a_single_file() -> TestResult {
    let dir = single_file(&shard(&json!({"a": tensor("U8", &[1], 0, 1)}), &[0]))?;
    let single = dir.path().join(SINGLE);
    for index_error in [entry_not_found, unreachable] {
        let requests = RefCell::new(Vec::new());
        let weights = Qwen35Weights::from_downloads(|file, _| {
            requests.borrow_mut().push(file.to_string());
            match file {
                SINGLE => Ok(single.clone()),
                _ => Err(index_error(file)),
            }
        })?;
        assert_eq!(weights.len(), 1);
        assert_eq!(requests.into_inner(), [INDEX, SINGLE]);
    }

    // With no single file either, an unreachable index stays the reported cause, while a
    // repository known to have no index reports the file it lacks.
    for (index_error, expected) in [
        (unreachable as fn(&str) -> HubError, INDEX),
        (entry_not_found, SINGLE),
    ] {
        let result = Qwen35Weights::from_downloads(|file, _| match file {
            INDEX => Err(index_error(file)),
            _ => Err(entry_not_found(file)),
        });
        match result {
            Err(WeightsError::Hub(err)) => {
                let err = err.to_string();
                assert!(err.contains(expected), "{err}");
                assert_eq!(err.contains(INDEX), expected == INDEX, "{err}");
            }
            other => panic!("{expected}: {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn offline_hub_loads_a_cached_single_file() -> TestResult {
    let cache = tempfile::tempdir()?;
    let repo = cache.path().join("models--owner--name");
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = repo.join("snapshots").join(sha);
    fs::create_dir_all(repo.join("refs"))?;
    fs::create_dir_all(&snapshot)?;
    fs::write(repo.join("refs/main"), sha)?;
    // Nothing listens on this port, so every request fails.
    let inner = hf_hub::HFClient::builder()
        .cache_dir(cache.path())
        .endpoint("http://127.0.0.1:1")
        .retry_max_attempts(0)
        .build()?;
    let client = HubClient::from_raw(HFClientSync::from_inner(inner)?);
    let requests = RefCell::new(Vec::new());
    let load = || {
        requests.borrow_mut().clear();
        Qwen35Weights::from_downloads(|file, commit| {
            requests.borrow_mut().push(file.to_string());
            client.download_file("owner/name", file, commit)
        })
    };

    // Without cached files the error is the failed request.
    match load() {
        Err(WeightsError::Hub(err)) => {
            let source = err.source().and_then(|e| e.downcast_ref());
            assert!(matches!(source, Some(HFError::Request { .. })), "{err:?}");
        }
        other => panic!("{other:?}"),
    }

    let file = shard(&json!({"a": tensor("F32", &[1], 0, 4)}), &f32_bytes(&[1.5]));
    fs::write(snapshot.join(SINGLE), file)?;
    let mut value = [0.0];
    load()?.read_f32_into("a", &mut value)?;
    assert_eq!(value, [1.5]);
    assert_eq!(*requests.borrow(), [INDEX, SINGLE]);

    // A cached record that the repository has no index does not change the result.
    let absent = repo.join(".no_exist").join(sha);
    fs::create_dir_all(&absent)?;
    fs::write(absent.join(INDEX), "")?;
    assert_eq!(load()?.len(), 1);
    Ok(())
}

#[test]
fn hub_shards_come_from_the_commit_of_the_index() -> TestResult {
    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let (one, two) = ("one.safetensors", "sub/two.safetensors");
    let one_value =
        |v: f32, name: &str| shard(&json!({name: tensor("F32", &[1], 0, 4)}), &f32_bytes(&[v]));
    let hub = tempfile::tempdir()?;
    for (commit, [x, y]) in [(A, [1.0, 2.0]), (B, [10.0, 20.0])] {
        let dir = hub.path().join(commit);
        fs::create_dir_all(dir.join("sub"))?;
        write_index(&dir, json!({"x": one, "y": two}))?;
        fs::write(dir.join(one), one_value(x, "x"))?;
        fs::write(dir.join(two), one_value(y, "y"))?;
    }

    // `main` moved from A to B after the index and the first shard were cached at A. A Hub that
    // answers a request for A with B must not get its shard into the checkpoint either.
    for (commit_of_a, mixed) in [(A, false), (B, true)] {
        let cache = tempfile::tempdir()?;
        let repo = cache.path().join("models--owner--name");
        let snapshot = repo.join("snapshots").join(A);
        fs::create_dir_all(repo.join("refs"))?;
        fs::create_dir_all(&snapshot)?;
        fs::write(repo.join("refs/main"), A)?;
        for file in [INDEX, one] {
            fs::copy(hub.path().join(A).join(file), snapshot.join(file))?;
        }
        let commits = vec![("main", B), (A, commit_of_a)];
        let (endpoint, requests) = crate::hub::mock_hub(hub.path().to_path_buf(), commits)?;
        let inner = hf_hub::HFClient::builder()
            .cache_dir(cache.path())
            .endpoint(endpoint)
            .retry_max_attempts(0)
            .build()?;
        let client = HubClient::from_raw(HFClientSync::from_inner(inner)?);
        let result = Qwen35Weights::from_hub(&client, "owner/name", Some("main"));

        if mixed {
            assert!(
                matches!(&result, Err(WeightsError::SnapshotMismatch(shard, index))
                    if shard.ends_with(Path::new(B).join(two)) && *index == snapshot.join(INDEX)),
                "{result:?}"
            );
        } else {
            let (weights, mut x, mut y) = (result?, [0.0], [0.0]);
            weights.read_f32_into("x", &mut x)?;
            weights.read_f32_into("y", &mut y)?;
            assert_eq!((x, y), ([1.0], [2.0]));
            assert!(snapshot.join(two).exists());
            assert!(!repo.join("snapshots").join(B).exists());
        }
        // Only the missing shard was requested, and only at the commit of the index.
        let requests = requests.lock().map_err(|e| e.to_string())?;
        assert!(!requests.is_empty());
        assert!(
            requests.iter().all(|r| *r == format!("{A}/{two}")),
            "{requests:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "downloads the 1.7 GB Qwen/Qwen3.5-0.8B checkpoint unless it is cached"]
fn published_checkpoint_matches_its_config() -> TestResult {
    let revision = Some("2fc06364715b967f1860aea9cf38778875588b17");
    let weights = Qwen35Weights::from_hub(&HubClient::new()?, "Qwen/Qwen3.5-0.8B", revision)?;
    let config = Qwen35Config::from_json_str(CONFIG_0_8B)?.text_config;
    assert_eq!(weights.len(), 488);
    assert!(weights.has_mtp());
    let infos = weights
        .tensor_names()
        .filter_map(|name| weights.tensor_info(name));
    assert_eq!(infos.map(|i| i.num_bytes).sum::<usize>(), 1_746_882_752);

    let embeddings = "model.language_model.embed_tokens.weight";
    let info = weights.tensor_info(embeddings).ok_or(embeddings)?;
    assert_eq!(info.shape, [config.vocab_size, config.hidden_size]);
    let mut norm = vec![0.0; config.hidden_size];
    weights.read_f32_into("model.language_model.norm.weight", &mut norm)?;
    assert!(norm.iter().all(|v| v.is_finite() && *v != 0.0));
    Ok(())
}

/// Word pattern of the published tokenizers, which only loads with the `tokenizers/regex` feature.
const SPLIT_REGEX: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// Writes a tokenizer with the listed special tokens, numbered from 0, and then the letter `a`.
fn write_tokenizer(tokens: &[&str]) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let added = tokens.iter().enumerate().map(|(id, token)| {
        json!({"id": id, "content": token, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    });
    let vocab = tokens.iter().chain(&["a"]).enumerate();
    let vocab: serde_json::Map<_, _> = vocab.map(|(id, t)| (t.to_string(), json!(id))).collect();
    let file = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added.collect::<Vec<_>>(),
        "normalizer": null, "post_processor": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT_REGEX}, "behavior": "Isolated",
                "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                "use_regex": false}]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": []}
    });
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("tokenizer.json"), file.to_string())?;
    Ok(dir)
}

const SPECIAL_TOKENS: [&str; 7] = [
    "<|endoftext|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|im_start|>",
];

#[test]
fn tokenizer_stops_at_the_end_of_turn_and_of_text() -> TestResult {
    let dir = write_tokenizer(&SPECIAL_TOKENS)?;
    let tokenizer = Qwen35Tokenizer::from_dir(dir.path())?;
    assert_eq!(tokenizer.stop_token_ids(), [1, 0]);
    let ids = tokenizer.encode("<|vision_start|><|image_pad|><|vision_end|>a<|im_end|>")?;
    assert_eq!(ids, [2, 4, 3, 7, 1]);
    assert_eq!(format!("{tokenizer:?}"), "Qwen35Tokenizer { .. }");
    Ok(())
}

#[test]
fn decode_inverts_encode_and_drops_special_tokens_on_request() -> TestResult {
    let dir = write_tokenizer(&SPECIAL_TOKENS)?;
    let tokenizer = Qwen35Tokenizer::from_dir(dir.path())?;
    let text = "<|vision_start|><|image_pad|><|vision_end|>a<|im_end|>";
    let ids = tokenizer.encode(text)?;
    assert_eq!(tokenizer.decode(&ids, false)?, text);
    assert_eq!(tokenizer.decode(&ids, true)?, "a");
    assert_eq!(tokenizer.decode(&[], false)?, "");
    Ok(())
}

#[test]
fn tokenizer_rejects_missing_tokens_and_files() -> TestResult {
    for missing in SPECIAL_TOKENS {
        let tokens: Vec<_> = SPECIAL_TOKENS
            .into_iter()
            .filter(|t| *t != missing)
            .collect();
        let dir = write_tokenizer(&tokens)?;
        match Qwen35Tokenizer::from_dir(dir.path()).err() {
            Some(Qwen35Error::Tokenizer(e)) => assert!(e.to_string().contains(missing), "{e}"),
            other => panic!("{missing}: {other:?}"),
        }
    }
    let dir = tempfile::tempdir()?;
    let result = Qwen35Tokenizer::from_dir(dir.path()).err();
    assert!(matches!(result, Some(Qwen35Error::Io { .. })), "{result:?}");
    fs::write(dir.path().join("tokenizer.json"), "{}")?;
    let result = Qwen35Tokenizer::from_dir(dir.path()).err();
    assert!(
        matches!(result, Some(Qwen35Error::Tokenizer(_))),
        "{result:?}"
    );
    Ok(())
}

/// Formats without a generation prompt.
fn format_turns(messages: &[Message]) -> Result<String, Qwen35Error> {
    let options = ChatTemplateOptions {
        add_generation_prompt: false,
        ..Default::default()
    };
    Qwen35Tokenizer::format_chat(messages, &[], &options)
}

#[test]
fn json_keeps_key_order_and_spaces_separators() -> TestResult {
    let text = r#"{"z": [1, -2, {"b": null, "a": true}], "a<b>&": "é\n\"\\\u001f\u007f, : 😀", "e": [], "o": {}}"#;
    let value: Value = serde_json::from_str(text)?;
    assert_eq!(json(&value), text.replace("\\u007f", "\u{7f}"));
    Ok(())
}

#[test]
fn json_floats_match_reference_text() {
    for (value, expected) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (1e-4, "0.0001"),
        (0.00012345, "0.00012345"),
        (1e-5, "1e-05"),
        (1e-7, "1e-07"),
        (-3.5e-6, "-3.5e-06"),
        (1e15, "1000000000000000.0"),
        (9999999999999998.0, "9999999999999998.0"),
        (1e16, "1e+16"),
        (1.5e300, "1.5e+300"),
        (123456789.125, "123456789.125"),
        (0.30000000000000004, "0.30000000000000004"),
        // Halfway between two shortest texts; the even digit is kept.
        (1041030259525362.2, "1041030259525362.2"),
        (9.999e-5, "9.999e-05"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
    ] {
        assert_eq!(json(&json!(value)), expected);
        assert_eq!(
            json(&json!({"x": [value]})),
            format!("{{\"x\": [{expected}]}}")
        );
    }
    assert_eq!(
        json(&json!([u64::MAX, i64::MIN])),
        "[18446744073709551615, -9223372036854775808]"
    );
}

#[test]
fn chat_writes_argument_scalars_as_text() -> TestResult {
    let arguments = json!({"n": null, "t": true, "f": false, "s": " a\nb<c> ", "i": 7,
        "x": 1e-5, "o": {"k": [true, null]}, "e": ""});
    let mut call = Message::new(Role::Assistant, "");
    call.tool_calls.push(ToolCall {
        name: "act".into(),
        arguments: arguments.as_object().ok_or("object")?.clone(),
    });
    let prompt = format_turns(&[Message::new(Role::User, "Go"), call])?;
    let parameters = [
        ("n", "None"),
        ("t", "True"),
        ("f", "False"),
        ("s", " a\nb<c> "),
        ("i", "7"),
        ("x", "1e-05"),
        ("o", "{\"k\": [true, null]}"),
        ("e", ""),
    ]
    .map(|(name, value)| format!("<parameter={name}>\n{value}\n</parameter>\n"))
    .concat();
    assert_eq!(
        prompt,
        format!(
            "<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n\
             <tool_call>\n<function=act>\n{parameters}</function>\n</tool_call><|im_end|>\n"
        )
    );
    Ok(())
}

#[test]
fn chat_keeps_reasoning_only_after_the_last_query() -> TestResult {
    let thought = "<think>\nold\n</think>\n\nanswer";
    let messages = [
        Message::new(Role::User, "q"),
        Message::new(Role::Assistant, thought),
        Message::new(Role::User, "<tool_response>\nr\n</tool_response>"),
        Message::new(Role::Assistant, thought),
    ];
    let kept = "<|im_start|>assistant\n<think>\nold\n</think>\n\nanswer<|im_end|>\n";
    assert_eq!(format_turns(&messages)?.matches(kept).count(), 2);

    let mut messages = messages.to_vec();
    messages.push(Message::new(Role::User, "next"));
    let prompt = format_turns(&messages)?;
    assert!(!prompt.contains("old"), "{prompt}");
    assert_eq!(
        prompt
            .matches("<|im_start|>assistant\nanswer<|im_end|>\n")
            .count(),
        2
    );

    let mut explicit = Message::new(Role::Assistant, "a</think>b");
    explicit.reasoning_content = Some(" why ".into());
    let prompt = format_turns(&[Message::new(Role::User, "q"), explicit])?;
    assert!(
        prompt.ends_with("<think>\nwhy\n</think>\n\na</think>b<|im_end|>\n"),
        "{prompt}"
    );
    Ok(())
}

/// Only a message that both opens and closes the tool result tag is not a query.
#[test]
fn chat_counts_an_unclosed_tool_result_as_a_query() -> TestResult {
    let answer = Message::new(Role::Assistant, "<think>\nold\n</think>\n\nanswer");
    for query in ["<tool_response> is a tag", "What is </tool_response>"] {
        let alone = format_turns(&[Message::new(Role::User, query)])?;
        assert_eq!(alone, format!("<|im_start|>user\n{query}<|im_end|>\n"));
        let first = Message::new(Role::User, "q");
        let prompt = format_turns(&[first, answer.clone(), Message::new(Role::User, query)])?;
        assert!(!prompt.contains("old"), "{prompt}");
    }
    Ok(())
}

#[test]
fn default_prompt_ends_with_an_empty_reasoning_block() -> TestResult {
    let user = [Message::new(Role::User, "q")];
    let mut options = ChatTemplateOptions::default();
    let prompt = Qwen35Tokenizer::format_chat(&user, &[], &options)?;
    let start = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(prompt, format!("{start}<think>\n\n</think>\n\n"));
    options.enable_thinking = true;
    let prompt = Qwen35Tokenizer::format_chat(&user, &[], &options)?;
    assert_eq!(prompt, format!("{start}<think>\n"));

    let mut image = Message::new(Role::User, "q");
    image.content.push(ContentPart::Image);
    let prompt = Qwen35Tokenizer::format_chat(&[image], &[], &ChatTemplateOptions::default())?;
    assert!(prompt.contains("<|image_pad|>"), "{prompt}");
    assert!(!prompt.contains("Picture 1:"), "{prompt}");
    Ok(())
}

#[test]
fn chat_gives_later_answers_an_empty_reasoning_block() -> TestResult {
    let messages = [
        Message::new(Role::User, "q"),
        Message::new(Role::Assistant, "Hi"),
        Message::new(Role::Assistant, ""),
    ];
    assert_eq!(
        format_turns(&messages)?,
        "<|im_start|>user\nq<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\nHi<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n"
    );
    Ok(())
}

#[test]
fn chat_splits_reasoning_at_the_outer_tags_and_keeps_indentation() -> TestResult {
    let format = |answer: &str| {
        format_turns(&[
            Message::new(Role::User, "q"),
            Message::new(Role::Assistant, answer),
        ])
    };
    let start = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\na\n</think>\n\n";
    assert_eq!(
        format("<think>\na\n</think>\nb</think>\n\nc")?,
        format!("{start}c<|im_end|>\n")
    );
    assert_eq!(
        format("<think>\na\n</think>\n\n  b\n c")?,
        format!("{start}  b\n c<|im_end|>\n")
    );
    Ok(())
}

/// Only a tool result that follows another message opens a user turn.
#[test]
fn chat_opens_no_turn_for_a_leading_tool_result() -> TestResult {
    let result = Message::new(Role::Tool, "r");
    let user = Message::new(Role::User, "q");
    let tail = "\n<tool_response>\nr\n</tool_response><|im_end|>\n<|im_start|>user\nq<|im_end|>\n";
    assert_eq!(format_turns(&[result.clone(), user.clone()])?, tail);
    let messages = [Message::new(Role::System, "S"), result, user];
    let expected = format!("<|im_start|>system\nS<|im_end|>\n<|im_start|>user{tail}");
    assert_eq!(format_turns(&messages)?, expected);
    Ok(())
}

#[test]
fn chat_numbers_images_and_videos_across_messages() -> TestResult {
    let mut first = Message::new(Role::User, "a");
    first
        .content
        .extend([ContentPart::Image, ContentPart::Video]);
    let mut second = Message::new(Role::Tool, "b");
    second.content.push(ContentPart::Image);
    let options = ChatTemplateOptions {
        add_vision_id: true,
        add_generation_prompt: false,
        ..Default::default()
    };
    assert_eq!(
        Qwen35Tokenizer::format_chat(&[first, second], &[], &options)?,
        "<|im_start|>user\naPicture 1: <|vision_start|><|image_pad|><|vision_end|>\
         Video 1: <|vision_start|><|video_pad|><|vision_end|><|im_end|>\n\
         <|im_start|>user\n<tool_response>\n\
         bPicture 2: <|vision_start|><|image_pad|><|vision_end|>\n</tool_response><|im_end|>\n"
    );
    Ok(())
}

#[test]
fn chat_writes_an_empty_system_turn_only_without_tools() -> TestResult {
    let messages = [
        Message::new(Role::System, " "),
        Message::new(Role::User, "q"),
    ];
    let prompt = format_turns(&messages)?;
    assert!(
        prompt.starts_with("<|im_start|>system\n<|im_end|>\n"),
        "{prompt}"
    );
    let tools = [ToolDefinition(json!({"name": "f"}))];
    let prompt = Qwen35Tokenizer::format_chat(&messages, &tools, &Default::default())?;
    assert!(
        prompt.contains("</IMPORTANT><|im_end|>\n<|im_start|>user\nq"),
        "{prompt}"
    );
    Ok(())
}

#[test]
fn chat_rejects_invalid_messages() {
    let user = Message::new(Role::User, "q");
    let system = Message::new(Role::System, "s");
    let with = |part: ContentPart| {
        let mut message = system.clone();
        message.content.push(part);
        message
    };
    for (messages, expected) in [
        (vec![], "no user query"),
        (vec![system.clone()], "no user query"),
        (
            vec![Message::new(Role::User, "<tool_response></tool_response>")],
            "no user query",
        ),
        (vec![user.clone(), system.clone()], "system"),
        (vec![with(ContentPart::Image), user.clone()], "system"),
        (vec![with(ContentPart::Video), user.clone()], "system"),
    ] {
        match format_turns(&messages) {
            Err(Qwen35Error::InvalidChatInput(e)) => assert!(e.contains(expected), "{e}"),
            other => panic!("{messages:?}: {other:?}"),
        }
    }
}

fn call_text(parameters: &str) -> String {
    format!("<tool_call>\n<function=act>\n{parameters}</function>\n</tool_call>")
}

#[test]
fn parser_reads_parameter_values() -> TestResult {
    for (raw, expected) in [
        ("0.5", json!(0.5)),
        ("1.10", json!(1.1)),
        ("-3", json!(-3)),
        ("true", json!(true)),
        ("True", json!(true)),
        ("False", json!(false)),
        ("None", json!(null)),
        ("null", json!(null)),
        ("007", json!("007")),
        ("-9.250086831160303", json!(-9.250086831160303)),
        ("1e400", json!("1e400")),
        ("18446744073709551615", json!(u64::MAX)),
        ("-0", json!(-0.0)),
        ("1e30", json!(1e30)),
        ("12345678901234567890123", json!("12345678901234567890123")),
        (
            "-12345678901234567890123",
            json!("-12345678901234567890123"),
        ),
        (
            "[12345678901234567890123]",
            json!([12345678901234567890123.0]),
        ),
        ("red cup", json!("red cup")),
        ("true story", json!("true story")),
        ("", json!("")),
        ("line 1\n\n  line 2\n", json!("line 1\n\n  line 2\n")),
        ("a < b && c > d", json!("a < b && c > d")),
        (
            "say </tool_call> and </think>",
            json!("say </tool_call> and </think>"),
        ),
        (
            "say <tool_call> and </think>",
            json!("say <tool_call> and </think>"),
        ),
        (
            r#"{"z": [1, {"a": null}], "b": "é"}"#,
            json!({"z": [1, {"a": null}], "b": "é"}),
        ),
    ] {
        let text = call_text(&format!("<parameter=v>\n{raw}\n</parameter>\n"));
        let output = parse_tool_calls(&text, &[]).map_err(|e| format!("{raw:?}: {e}"))?;
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(output.tool_calls[0].arguments["v"], expected, "{raw:?}");
        assert_eq!(
            (output.content.as_str(), output.reasoning_content),
            ("", None)
        );
    }
    Ok(())
}

/// Tool `name` with a single parameter `v` of the given type, without the `"function"` wrapper.
fn bare_tool(name: &str, parameter_type: Value) -> ToolDefinition {
    ToolDefinition(json!({
        "name": name,
        "parameters": {"type": "object", "properties": {"v": {"type": parameter_type}}},
    }))
}

/// `tool` inside the `"function"` wrapper.
fn wrapped(tool: &ToolDefinition) -> ToolDefinition {
    ToolDefinition(json!({"type": "function", "function": tool.0}))
}

#[test]
fn parser_keeps_the_text_of_string_parameters() -> TestResult {
    let other = bare_tool("other", json!("number"));
    let act = bare_tool("act", json!("string"));
    for tools in [
        [wrapped(&other), wrapped(&act)],
        [other.clone(), act.clone()],
    ] {
        for raw in [
            "1.10",
            "123",
            "true",
            "True",
            "false",
            "False",
            "null",
            "None",
            "12345678901234567890123",
            r#"{"a": 1.10}"#,
            "[1, 2]",
            r#""quoted""#,
            "red cup",
            "",
            " 1\n\n",
        ] {
            let text = call_text(&format!("<parameter=v>\n{raw}\n</parameter>\n"));
            let output = parse_tool_calls(&text, &tools)?;
            assert_eq!(
                output.tool_calls[0].arguments["v"],
                Value::String(raw.into()),
                "{raw:?} with {tools:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn parser_types_values_that_no_schema_declares_as_strings() -> TestResult {
    let nullable = bare_tool("act", json!(["string", "null"]));
    let number = bare_tool("act", json!("number"));
    let wrong_case = bare_tool("act", json!("String"));
    let padded = bare_tool("act", json!(" string "));
    let unknown_function = bare_tool("other", json!("string"));
    let unknown_parameter = ToolDefinition(json!({
        "name": "act",
        "parameters": {"type": "object", "properties": {"other": {"type": "string"}}},
    }));
    for tools in [
        vec![],
        vec![wrapped(&nullable)],
        vec![nullable],
        vec![wrapped(&number)],
        vec![number],
        vec![wrapped(&wrong_case)],
        vec![wrong_case],
        vec![wrapped(&padded)],
        vec![padded],
        vec![wrapped(&unknown_function)],
        vec![unknown_function],
        vec![wrapped(&unknown_parameter)],
        vec![unknown_parameter],
        // Malformed schemas.
        vec![ToolDefinition(json!(null))],
        vec![ToolDefinition(json!({"function": "act"}))],
        vec![ToolDefinition(json!({"name": "act"}))],
        vec![ToolDefinition(
            json!({"name": "act", "parameters": {"properties": ["v"]}}),
        )],
        vec![ToolDefinition(
            json!({"name": "act", "parameters": {"properties": {"v": "string"}}}),
        )],
    ] {
        for (raw, expected) in [
            ("1.10", json!(1.1)),
            ("123", json!(123)),
            ("true", json!(true)),
            ("True", json!(true)),
            ("false", json!(false)),
            ("False", json!(false)),
            ("null", json!(null)),
            ("None", json!(null)),
            ("red cup", json!("red cup")),
        ] {
            let text = call_text(&format!("<parameter=v>\n{raw}\n</parameter>\n"));
            let output = parse_tool_calls(&text, &tools)?;
            assert_eq!(
                output.tool_calls[0].arguments["v"], expected,
                "{raw:?} with {tools:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn parser_splits_text_and_several_calls() -> TestResult {
    let first = call_text("<parameter=z>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n");
    let output = parse_tool_calls(&format!("Moving now.\n\n{first}\n{}", call_text("")), &[])?;
    assert_eq!(output.content, "Moving now.");
    let calls = &output.tool_calls;
    assert_eq!((calls.len(), calls[0].name.as_str()), (2, "act"));
    assert!(calls[0].arguments.keys().eq(["z", "a"]));
    assert!(calls[1].arguments.is_empty());

    let output = parse_tool_calls(" Just text. ", &[])?;
    assert_eq!(
        (output.content.as_str(), output.tool_calls.len()),
        ("Just text.", 0)
    );
    Ok(())
}

#[test]
fn parser_splits_reasoning_with_or_without_its_opening_tag() -> TestResult {
    let call = call_text("<parameter=v>\n1\n</parameter>\n");
    for (text, reasoning, content, calls) in [
        (
            "<think>\nwhy\n</think>\n\nyes".to_string(),
            Some("why"),
            "yes",
            0,
        ),
        ("why\n</think>\n\nyes".to_string(), Some("why"), "yes", 0),
        ("<think>\n\n</think>\n\nyes".to_string(), None, "yes", 0),
        (
            format!("why\n</think>\n\nok\n\n{call}"),
            Some("why"),
            "ok",
            1,
        ),
        // A call drafted while reasoning is not made.
        (
            format!("{call}\n</think>\n\nno"),
            Some(call.as_str()),
            "no",
            0,
        ),
        // Without an open call, a parameter tag is only mentioned.
        (
            "I need <parameter=x> here.\n</think>\n\nThe answer is 4.".to_string(),
            Some("I need <parameter=x> here."),
            "The answer is 4.",
            0,
        ),
        (
            format!("I will fill <parameter=v> now.\n</think>{call}"),
            Some("I will fill <parameter=v> now."),
            "",
            1,
        ),
        (
            format!("{call} has <parameter=v>\n</think>\n\nno"),
            Some(format!("{call} has <parameter=v>").as_str()),
            "no",
            0,
        ),
        (
            "<think>use <parameter=x></think>no".to_string(),
            Some("use <parameter=x>"),
            "no",
            0,
        ),
        // A call tag that no function tag follows is only mentioned.
        (
            "I emit <tool_call> with <function=f> and <parameter=x>.\n</think>\n\nok".to_string(),
            Some("I emit <tool_call> with <function=f> and <parameter=x>."),
            "ok",
            0,
        ),
        (
            "<think>I emit <tool_call> with <parameter=x>.\n</think>\n\nok".to_string(),
            Some("I emit <tool_call> with <parameter=x>."),
            "ok",
            0,
        ),
        // Without an open parameter, a call that was started is a draft.
        (
            "I emit <tool_call><function=f>.\n</think>\n\nok".to_string(),
            Some("I emit <tool_call><function=f>."),
            "ok",
            0,
        ),
        // After `<think>`, even an open call is a draft.
        (
            "<think>I emit <tool_call><function=f><parameter=x>.\n</think>\n\nok".to_string(),
            Some("I emit <tool_call><function=f><parameter=x>."),
            "ok",
            0,
        ),
        (
            "  <think>I emit <tool_call><function=f><parameter=x>\n</think>\n\nok".to_string(),
            Some("I emit <tool_call><function=f><parameter=x>"),
            "ok",
            0,
        ),
    ] {
        let output = parse_tool_calls(&text, &[])?;
        assert_eq!(output.reasoning_content.as_deref(), reasoning, "{text}");
        assert_eq!(
            (output.content.as_str(), output.tool_calls.len()),
            (content, calls),
            "{text}"
        );
    }
    Ok(())
}

/// Reasoning ends at its own closing tag, not at one in a parameter value of the call after it.
#[test]
fn parser_keeps_a_closing_tag_in_a_value_after_a_mentioned_call_tag() -> TestResult {
    let call = call_text("<parameter=v>\nsay </think> x\n</parameter>\n");
    let output = parse_tool_calls(&format!("Use <tool_call> now.\n</think>\n\n{call}"), &[])?;
    let reasoning = output.reasoning_content.as_deref();
    assert_eq!(reasoning, Some("Use <tool_call> now."));
    assert_eq!((output.content.as_str(), output.tool_calls.len()), ("", 1));
    assert_eq!(output.tool_calls[0].arguments["v"], "say </think> x");
    Ok(())
}

#[test]
fn parser_rejects_malformed_tags() {
    let value = "<parameter=v>\n1\n</parameter>\n";
    for text in [
        "<think>\nnever closed".to_string(),
        "<tool_call>".to_string(),
        "<tool_call>\n{\"name\": \"act\"}\n</tool_call>".to_string(),
        "text </tool_call>".to_string(),
        "why\n</think>\n\nyes</think>".to_string(),
        format!(
            "{}\n</think>",
            call_text("<parameter=v>\n</think>\n</parameter>\n")
        ),
        // The mentioned tag does not hide the unclosed call after it.
        "Use <tool_call> now.\n<tool_call>\n<function=act>\n<parameter=v>\nsay </think> x"
            .to_string(),
        format!("<tool_call>\n<function=act>\n{value}</function>"),
        format!("<tool_call>\n<function=act>\n{value}</tool_call>"),
        format!("<tool_call>\n<function=>\n{value}</function>\n</tool_call>"),
        format!("<tool_call>\n<function=act\n{value}</function>\n</tool_call>"),
        call_text("<parameter=v>\n1\n"),
        format!("<tool_call>\n<function=a<b >\n{value}</function>\n</tool_call>"),
        format!("<tool_call>\n<function=a<b>\n{value}</function>\n</tool_call>"),
        format!("<tool_call>\n<function=a\nb>\n{value}</function>\n</tool_call>"),
        call_text("<parameter=a<b>\n1\n</parameter>\n"),
        call_text("<parameter=>\n1\n</parameter>\n"),
        call_text("<parameter=   >\n1\n</parameter>\n"),
        format!("<tool_call>\n<function=   >\n{value}</function>\n</tool_call>"),
        call_text("<parameter= v >\n1\n</parameter>\n"),
        format!("<tool_call>\n<function= act >\n{value}</function>\n</tool_call>"),
        call_text("<parameter=u>1<parameter=v>2</parameter>\n"),
        call_text("<parameter=u>1</function></parameter>\n"),
        call_text("stray text\n"),
        call_text(&format!("<parameter=u>\n1\n{value}")),
        call_text(&format!("{value}{value}")),
        format!("{}\n{}", call_text("<parameter=u>\n1\n"), call_text(value)),
    ] {
        let result = parse_tool_calls(&text, &[]);
        assert!(
            matches!(result, Err(Qwen35Error::InvalidToolCall(_))),
            "{text}: {result:?}"
        );
    }
}

#[test]
fn parsed_calls_format_back_to_the_same_text() -> TestResult {
    let call = call_text(
        "<parameter=pose>\n{\"y\": 0.2, \"x\": [1e-05, 2]}\n</parameter>\n\
         <parameter=fast>\nTrue\n</parameter>\n<parameter=note>\na\n\nb\n</parameter>\n",
    );
    let text = format!("Moving.\n\n{call}\n{call}");
    let output = parse_tool_calls(&format!("<think>\nwhy\n</think>\n\n{text}"), &[])?;
    let mut message = Message::new(Role::Assistant, output.content);
    message.reasoning_content = output.reasoning_content;
    message.tool_calls = output.tool_calls;
    let prompt = format_turns(&[Message::new(Role::User, "q"), message])?;
    assert!(
        prompt.ends_with(&format!("<think>\nwhy\n</think>\n\n{text}<|im_end|>\n")),
        "{prompt}"
    );
    Ok(())
}

/// A string argument goes back into the next prompt as the model wrote it.
#[test]
fn string_arguments_keep_their_text_in_the_next_prompt() -> TestResult {
    let parameter = "<parameter=v>\n1.10\n</parameter>";
    let text = call_text(&format!("{parameter}\n"));
    let format_next = |tools: &[ToolDefinition]| -> Result<String, Qwen35Error> {
        let output = parse_tool_calls(&text, tools)?;
        let mut message = Message::new(Role::Assistant, output.content);
        message.tool_calls = output.tool_calls;
        let messages = [Message::new(Role::User, "q"), message];
        Qwen35Tokenizer::format_chat(&messages, tools, &Default::default())
    };
    let tool = bare_tool("act", json!("string"));
    for tools in [[wrapped(&tool)], [tool]] {
        let prompt = format_next(&tools)?;
        assert!(prompt.contains(parameter), "{prompt}");
    }

    // Without the schema the value is a number, which loses the trailing zero.
    let prompt = format_next(&[])?;
    assert!(
        prompt.contains("<parameter=v>\n1.1\n</parameter>"),
        "{prompt}"
    );
    Ok(())
}
