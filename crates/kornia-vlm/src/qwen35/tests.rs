use std::error::Error;
use std::fs;

use serde_json::{json, Value};

use super::*;

type TestResult = Result<(), Box<dyn Error>>;
/// Name and accessor of a dimension of `T`.
type Dimension<T> = (&'static str, fn(&mut T) -> &mut usize);

const CONFIG_0_8B: &str = include_str!("../../tests/fixtures/qwen35/config_0.8b.json");
const CONFIG_2B: &str = include_str!("../../tests/fixtures/qwen35/config_2b.json");
const CONFIG_9B: &str = include_str!("../../tests/fixtures/qwen35/config_9b.json");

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
fn validate_rejects_non_finite_floats() -> TestResult {
    let config = Qwen35Config::from_json_str(CONFIG_0_8B)?;
    for value in [f64::INFINITY, f64::NAN] {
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
