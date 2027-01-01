use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use safetensors::Dtype;
use serde::Deserialize;
use serde_json::{json, Value};

use super::attention::KvCache;
use super::decoder_tests::{assert_close, max_abs_diff, Checkpoint, CONFIG, ORACLE};
use super::model::LayerState;
use super::ops::Bf16Matrix;
use super::tests::hub_client;
use super::weights::{f32_from_bf16, Qwen35Weights};
use super::*;
use crate::hub::{mock_hub, HubClient};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const ORACLE_08B: &str = include_str!("../../tests/fixtures/qwen35/pr2_08b_oracle.json");
const EMBED: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";
const LM_HEAD: &str = "lm_head.weight";
/// Sizes of the tiny checkpoint.
const HIDDEN: usize = 16;
const VOCAB: usize = 32;
/// Largest accepted difference from the reference logits.
const TOLERANCE: f32 = 1e-5;

/// Writes the checkpoint and its configuration to a directory.
fn write(checkpoint: &Checkpoint, config: &str) -> TestResult<tempfile::TempDir> {
    let (dir, _) = checkpoint.weights()?;
    fs::write(dir.path().join("config.json"), config)?;
    Ok(dir)
}

fn load(checkpoint: &Checkpoint, config: &str) -> TestResult<Result<Qwen35Model, Qwen35Error>> {
    Ok(Qwen35Model::from_dir(write(checkpoint, config)?.path()))
}

fn tiny_model() -> TestResult<Qwen35Model> {
    Ok(load(&Checkpoint::tiny()?, CONFIG)??)
}

/// The tiny configuration with one changed text; the text must occur.
fn config_with(from: &str, to: &str) -> String {
    let config = CONFIG.replacen(from, to, 1);
    assert_ne!(config, CONFIG);
    config
}

fn untied_config() -> String {
    let field = r#""tie_word_embeddings": "#;
    config_with(&format!("{field}true"), &format!("{field}false"))
}

/// Token ids and reference logits of the prompt, one row per token, then of the decode step.
fn reference() -> TestResult<(Vec<u32>, Vec<Vec<f32>>)> {
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let mut ids: Vec<u32> = serde_json::from_value(oracle["prompt_ids"].clone())?;
    ids.push(serde_json::from_value(oracle["decode_id"].clone())?);
    let mut logits: Vec<Vec<f32>> = serde_json::from_value(oracle["prefill"]["logits"].clone())?;
    logits.push(serde_json::from_value(
        oracle["decode_step_1"]["logits"].clone(),
    )?);
    Ok((ids, logits))
}

/// Everything that the layers remember.
fn memory(state: &Qwen35State) -> Vec<Vec<f32>> {
    let buffers = |layer: &LayerState| match layer {
        LayerState::Linear(state, _) => [state.conv_state.clone(), state.recurrent_state.clone()],
        LayerState::Full(cache, _) => [cache.k.clone(), cache.v.clone()],
    };
    state.layers.iter().flat_map(buffers).collect()
}

fn invalid_input<T: std::fmt::Debug>(result: Result<T, Qwen35Error>) -> String {
    match result {
        Err(Qwen35Error::InvalidInput(reason)) => reason,
        other => panic!("{other:?}"),
    }
}

/// Exchanges the cache of layer 3, the full attention layer of the tiny model, with `other`.
fn swap_cache(state: &mut Qwen35State, other: &mut KvCache) {
    match &mut state.layers[3] {
        LayerState::Full(cache, _) => std::mem::swap(cache, other),
        layer => panic!("{layer:?}"),
    }
}

/// The most likely token.
fn argmax(logits: &[f32]) -> u32 {
    let best = (0u32..).zip(logits).max_by(|a, b| a.1.total_cmp(b.1));
    best.map_or(0, |(id, _)| id)
}

#[test]
fn logits_match_the_reference() -> TestResult {
    let model = tiny_model()?;
    let (ids, expected) = reference()?;
    let mut state = model.new_state(ids.len())?;
    assert_eq!((state.position(), state.max_context_len()), (0, 6));
    let mut buffer = None;
    for chunks in [vec![5, 1], vec![6], vec![3, 2, 1], vec![1; 6]] {
        let mut start = 0;
        for len in chunks {
            let end = start + len;
            let logits = model.forward(&ids[start..end], &mut state)?;
            assert_close(
                &format!("{start}..{end}"),
                logits,
                &expected[end - 1],
                TOLERANCE,
            );
            // Every call reuses one buffer.
            assert_eq!(*buffer.get_or_insert(logits.as_ptr()), logits.as_ptr());
            assert_eq!(state.position(), end);
            start = end;
        }
        state.reset();
        assert_eq!(state.position(), 0);
    }
    Ok(())
}

#[test]
fn embeddings_are_unscaled_and_the_last_norm_uses_the_configured_epsilon() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    // Layers that add nothing leave the embedding as the input of the last norm.
    for (name, (_, _, data)) in &mut checkpoint.0 {
        if ["out_proj", "o_proj", "down_proj"].map(|p| name.contains(p)) != [false; 3] {
            data.fill(0);
        }
    }
    let values = |name: &str| -> TestResult<Vec<f64>> {
        let (dtype, _, data) = checkpoint.0.get(name).ok_or("tensor")?;
        assert_eq!(*dtype, Dtype::BF16);
        let bits = data.as_chunks().0.iter();
        let values = bits.map(|b| f32_from_bf16(u16::from_le_bytes(*b)).into());
        Ok(values.collect())
    };
    let (embed, norm) = (values(EMBED)?, values(NORM)?);
    let model = load(&checkpoint, &config_with("1e-06", "0.05"))??;
    let mut state = model.new_state(VOCAB)?;
    for (id, row) in (0u32..).zip(embed.chunks(HIDDEN)) {
        let mean = row.iter().map(|x| x * x).sum::<f64>() / HIDDEN as f64;
        let scale = 1.0 / (mean + 0.05).sqrt();
        let normed = row.iter().zip(&norm).map(|(x, w)| (1.0 + w) * x * scale);
        let normed: Vec<f64> = normed.collect();
        let dot = |row: &[f64]| row.iter().zip(&normed).map(|(a, b)| a * b).sum::<f64>() as f32;
        let expected: Vec<f32> = embed.chunks(HIDDEN).map(dot).collect();
        let logits = model.forward(&[id], &mut state)?;
        assert_close(&format!("token {id}"), logits, &expected, 1e-6);
    }
    Ok(())
}

#[test]
fn untied_checkpoints_use_their_own_output_projection() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    let mut head = checkpoint.0.get(EMBED).ok_or("embedding")?.clone();
    // Row `i` becomes row `i + 1` of the embedding, and so do the logits.
    head.2.rotate_left(HIDDEN * 2);
    checkpoint.0.insert(LM_HEAD.into(), head);
    let (tied, untied) = (
        load(&checkpoint, CONFIG)??,
        load(&checkpoint, &untied_config())??,
    );
    // A tied model ignores the extra tensor.
    let model = tiny_model()?;
    let mut state = model.new_state(2)?;
    let mut expected = model.forward(&[5, 12], &mut state)?.to_vec();
    let mut state = tied.new_state(2)?;
    assert_eq!(tied.forward(&[5, 12], &mut state)?, expected);
    expected.rotate_left(1);
    let mut state = untied.new_state(2)?;
    assert_eq!(untied.forward(&[5, 12], &mut state)?, expected);
    Ok(())
}

#[test]
fn a_failed_layer_makes_the_state_unusable_until_reset() -> TestResult {
    let model = tiny_model()?;
    let mut state = model.new_state(6)?;
    let expected = model.forward(&[5, 12], &mut state)?.to_vec();
    state.reset();
    let empty = memory(&state);

    // Layer 3 rejects a cache with one head instead of two, after the layers before it ran.
    let mut cache = KvCache::try_new(6, 1, 32)?;
    swap_cache(&mut state, &mut cache);
    let reason = invalid_input(model.forward(&[5], &mut state));
    assert_eq!(reason, "cache is for other heads");
    swap_cache(&mut state, &mut cache);
    let half_advanced = memory(&state);
    assert_ne!(half_advanced, empty);

    // The state has its own cache again, but its layers have seen different tokens.
    for _ in 0..2 {
        let reason = invalid_input(model.forward(&[5], &mut state));
        assert_eq!(reason, "the state must be reset after an error");
        assert_eq!(memory(&state), half_advanced);
    }
    state.reset();
    assert_eq!(memory(&state), empty);
    assert_eq!(model.forward(&[5, 12], &mut state)?, expected);
    Ok(())
}

#[test]
fn a_full_cache_in_a_layer_is_not_reported_as_a_rejected_call() -> TestResult {
    let model = tiny_model()?;
    let mut state = model.new_state(6)?;
    let expected = model.forward(&[5, 12], &mut state)?.to_vec();
    state.reset();

    // The state has room for both tokens, but the cache of layer 3 only for the first.
    let mut cache = KvCache::try_new(1, 2, 32)?;
    swap_cache(&mut state, &mut cache);
    // `ContextLengthExceeded` would promise that the state is as it was.
    let reason = invalid_input(model.forward(&[5, 12], &mut state));
    let full = "1 cached and 1 new tokens exceed the context length 1";
    assert_eq!((reason.as_str(), state.position()), (full, 1));
    swap_cache(&mut state, &mut cache);

    let reason = invalid_input(model.forward(&[12], &mut state));
    assert_eq!(reason, "the state must be reset after an error");
    state.reset();
    assert_eq!(model.forward(&[5, 12], &mut state)?, expected);
    Ok(())
}

#[test]
fn rejected_calls_leave_the_state_unchanged() -> TestResult {
    // The other model has the same weights, so that only its identity differs.
    let (model, other) = (tiny_model()?, tiny_model()?);
    let (ids, expected) = reference()?;
    let mut state = model.new_state(ids.len())?;
    model.forward(&ids[..5], &mut state)?;
    let before = memory(&state);

    let reason = invalid_input(other.forward(&[11], &mut state));
    assert_eq!(reason, "the state is from another model");
    assert_eq!(
        invalid_input(model.forward(&[], &mut state)),
        "token_ids is empty"
    );
    let reason = invalid_input(model.forward(&[VOCAB as u32], &mut state));
    assert_eq!(reason, "token id 32 is not less than vocab_size 32");
    let mut roomy = model.new_state(6)?;
    // The bad id comes last: none of the tokens before it may run.
    invalid_input(model.forward(&[5, 12, u32::MAX], &mut roomy));
    assert_eq!(
        (
            roomy.position(),
            memory(&roomy)[0][..].iter().any(|v| *v != 0.0)
        ),
        (0, false)
    );
    let err = model.forward(&[11, 11], &mut state).unwrap_err();
    assert!(
        matches!(
            err,
            Qwen35Error::ContextLengthExceeded {
                current: 5,
                added: 2,
                max: 6
            }
        ),
        "{err:?}"
    );

    assert_eq!((state.position(), memory(&state)), (5, before));
    assert_close(
        "next",
        model.forward(&[11], &mut state)?,
        &expected[5],
        TOLERANCE,
    );
    Ok(())
}

#[test]
fn context_length_is_bounded_by_the_configuration() -> TestResult {
    let model = tiny_model()?;
    let max = model.config().text_config.max_position_embeddings;
    assert_eq!(max, 128);
    for len in [0, max + 1, usize::MAX] {
        let reason = invalid_input(model.new_state(len));
        assert_eq!(reason, format!("max_context_len {len} is not in 1..=128"));
    }
    for len in [1, max] {
        assert_eq!(model.new_state(len)?.max_context_len(), len);
    }
    // A damaged configuration may allow more than any allocation.
    let config = config_with(
        r#""max_position_embeddings": 128"#,
        r#""max_position_embeddings": 1152921504606846976"#,
    );
    let err = load(&Checkpoint::tiny()?, &config)??.new_state(1 << 60);
    assert!(matches!(err, Err(Qwen35Error::InvalidConfig(_))), "{err:?}");
    Ok(())
}

#[test]
fn non_finite_activations_spoil_the_state_until_reset() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    let (_, _, data) = checkpoint.0.get_mut(EMBED).ok_or("embedding")?;
    // The embedding of token 5; a separate output projection keeps the NaN out of other logits.
    let clean = data.clone();
    data[5 * HIDDEN * 2..][..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    let head = (Dtype::BF16, vec![VOCAB, HIDDEN], clean);
    checkpoint.0.insert(LM_HEAD.into(), head);
    let model = load(&checkpoint, &untied_config())??;
    let mut state = model.new_state(4)?;
    let expected = model.forward(&[12], &mut state)?.to_vec();
    assert!(expected.iter().all(|v| v.is_finite()));
    for id in [5, 12] {
        let logits = model.forward(&[id], &mut state)?;
        assert!(logits.iter().all(|v| v.is_nan()), "token {id}");
    }
    state.reset();
    assert_eq!(model.forward(&[12], &mut state)?, expected);
    Ok(())
}

#[test]
fn infinite_activations_can_leave_the_logits_finite() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    let name = "model.language_model.layers.3.self_attn.q_proj.weight";
    let (_, _, data) = checkpoint.0.get_mut(name).ok_or("projection")?;
    // The first row after the query of head 0 is a gate, which becomes exactly 0 or 1.
    let head_dim = tiny_model()?.config().text_config.head_dim;
    data[head_dim * HIDDEN * 2..][..2].copy_from_slice(&0xff80u16.to_le_bytes());
    let model = load(&checkpoint, CONFIG)??;
    let (ids, expected) = reference()?;
    let mut state = model.new_state(ids.len())?;
    let logits = model.forward(&ids, &mut state)?;
    assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
    let diff = max_abs_diff(logits, &expected[ids.len() - 1]);
    assert!(diff > 100.0 * TOLERANCE, "{diff:e}");
    Ok(())
}

#[test]
fn damaged_weights_spoil_the_logits_again_after_a_reset() -> TestResult {
    let mut checkpoint = Checkpoint::tiny()?;
    let (_, _, data) = checkpoint.0.get_mut(NORM).ok_or("norm")?;
    data[..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    let model = load(&checkpoint, CONFIG)??;
    let mut state = model.new_state(2)?;
    for round in 0..2 {
        let logits = model.forward(&[5, 12], &mut state)?;
        assert!(logits.iter().all(|v| v.is_nan()), "round {round}");
        // The last norm runs after the layers, which stay healthy.
        assert!(memory(&state).iter().flatten().all(|v| v.is_finite()));
        state.reset();
    }
    Ok(())
}

#[test]
fn bad_checkpoints_are_reported_with_their_cause() -> TestResult {
    let tiny = Checkpoint::tiny()?;
    let cause = |checkpoint: &Checkpoint, config: &str| -> TestResult<String> {
        match load(checkpoint, config)? {
            Err(err @ Qwen35Error::Weights(_)) => Ok(err.source().ok_or("no source")?.to_string()),
            other => panic!("{other:?}"),
        }
    };
    let missing = |name: &str| format!("missing tensor `{name}`");
    assert_eq!(cause(&tiny, &untied_config())?, missing(LM_HEAD));
    for name in [
        EMBED,
        NORM,
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.3.self_attn.o_proj.weight",
    ] {
        let mut broken = tiny.clone();
        broken.0.remove(name).ok_or("tensor")?;
        assert_eq!(cause(&broken, CONFIG)?, missing(name));
        let mut broken = tiny.clone();
        broken.0.get_mut(name).ok_or("tensor")?.1.insert(0, 1);
        assert!(cause(&broken, CONFIG)?.contains("has shape"), "{name}");
    }

    let dir = write(&tiny, CONFIG)?;
    let error = || Qwen35Model::from_dir(dir.path()).unwrap_err();
    let index = dir.path().join("model.safetensors.index.json");
    fs::write(&index, "{")?;
    assert!(matches!(error(), Qwen35Error::Json(_)));
    fs::remove_file(&index)?;
    for file in ["model.safetensors", "config.json"] {
        fs::remove_file(dir.path().join(file))?;
        match error() {
            Qwen35Error::Io { path, .. } => assert_eq!(path, dir.path().join(file)),
            other => panic!("{other:?}"),
        }
    }
    Ok(())
}

#[test]
fn debug_output_omits_the_buffers() -> TestResult {
    let model = tiny_model()?;
    let state = format!("{:?}", model.new_state(3)?);
    assert_eq!(
        state,
        "Qwen35State { position: 0, max_context_len: 3, poisoned: false, .. }"
    );
    let model = format!("{model:?}");
    assert!(model.starts_with("Qwen35Model { config: ") && model.ends_with(", .. }"));
    Ok(())
}

#[test]
fn hub_files_come_from_the_commit_of_the_config() -> TestResult {
    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let hub = tempfile::tempdir()?;
    let mut other = Checkpoint::tiny()?;
    other.0.get_mut(NORM).ok_or("norm")?.2.fill(0);
    for (commit, checkpoint) in [(A, Checkpoint::tiny()?), (B, other)] {
        fs::rename(write(&checkpoint, CONFIG)?.keep(), hub.path().join(commit))?;
    }

    // `main` moved from A to B after the configuration was cached at A. A Hub that answers a
    // request for A with B must not get its weights into the model either.
    for (commit_of_a, mixed) in [(A, false), (B, true)] {
        let cache = tempfile::tempdir()?;
        let repo = cache.path().join("models--owner--name");
        let snapshot = repo.join("snapshots").join(A);
        fs::create_dir_all(repo.join("refs"))?;
        fs::create_dir_all(&snapshot)?;
        fs::write(repo.join("refs/main"), A)?;
        let config = Path::new(A).join("config.json");
        fs::copy(hub.path().join(config), snapshot.join("config.json"))?;
        let commits = vec![("main", B), (A, commit_of_a)];
        let (endpoint, requests) = mock_hub(hub.path().to_path_buf(), commits)?;
        let client = hub_client(cache.path(), &endpoint)?;
        let result = Qwen35Model::from_client(&client, "owner/name", None);

        if mixed {
            assert!(
                matches!(&result, Err(Qwen35Error::Io { path, .. })
                    if *path == snapshot.join("model.safetensors")),
                "{result:?}"
            );
        } else {
            let model = result?;
            let (ids, expected) = reference()?;
            let mut state = model.new_state(6)?;
            let logits = model.forward(&ids, &mut state)?;
            assert_close("hub", logits, &expected[5], TOLERANCE);
        }
        let requests = requests.lock().map_err(|e| e.to_string())?;
        assert!(!requests.is_empty());
        assert!(requests.iter().all(|r| r.starts_with(A)), "{requests:?}");
    }
    Ok(())
}

#[test]
fn a_bad_hub_config_fails_before_any_weights_are_requested() -> TestResult {
    const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let unsupported = config_with(r#""model_type": "qwen3_5""#, r#""model_type": "other""#);
    for (config, is_json_error) in [("{", true), (unsupported.as_str(), false)] {
        // The Hub has valid weights, so that only the configuration can fail.
        let hub = tempfile::tempdir()?;
        let files = write(&Checkpoint::tiny()?, config)?.keep();
        fs::rename(files, hub.path().join(COMMIT))?;
        let commits = vec![("main", COMMIT), (COMMIT, COMMIT)];
        let (endpoint, requests) = mock_hub(hub.path().to_path_buf(), commits)?;
        let cache = tempfile::tempdir()?;
        let client = hub_client(cache.path(), &endpoint)?;
        let err = Qwen35Model::from_client(&client, "owner/name", None).unwrap_err();
        match err {
            Qwen35Error::Json(_) => assert!(is_json_error),
            Qwen35Error::InvalidConfig(_) => assert!(!is_json_error),
            other => panic!("{other:?}"),
        }
        let requests = requests.lock().map_err(|e| e.to_string())?;
        assert!(!requests.is_empty());
        assert!(
            requests.iter().all(|r| r.ends_with("/config.json")),
            "{requests:?}"
        );
    }
    Ok(())
}

#[test]
fn hub_files_come_from_the_requested_revision() -> TestResult {
    const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let hub = tempfile::tempdir()?;
    let files = write(&Checkpoint::tiny()?, CONFIG)?.keep();
    fs::rename(files, hub.path().join(COMMIT))?;
    // The Hub has no `main`, so that only the tag can be resolved.
    let commits = vec![("v1", COMMIT), (COMMIT, COMMIT)];
    let (endpoint, requests) = mock_hub(hub.path().to_path_buf(), commits)?;
    let cache = tempfile::tempdir()?;
    let client = hub_client(cache.path(), &endpoint)?;
    Qwen35Model::from_client(&client, "owner/name", Some("v1"))?;
    let requests = requests.lock().map_err(|e| e.to_string())?;
    let first = requests.first().ok_or("no requests")?;
    assert!(first.ends_with("v1/config.json"), "{requests:?}");
    Ok(())
}

#[test]
fn missing_hub_weights_are_a_hub_error() -> TestResult {
    const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let hub = tempfile::tempdir()?;
    fs::create_dir(hub.path().join(COMMIT))?;
    fs::write(hub.path().join(COMMIT).join("config.json"), CONFIG)?;
    let commits = vec![("main", COMMIT), (COMMIT, COMMIT)];
    let (endpoint, requests) = mock_hub(hub.path().to_path_buf(), commits)?;
    let cache = tempfile::tempdir()?;
    let client = hub_client(cache.path(), &endpoint)?;
    let err = Qwen35Model::from_client(&client, "owner/name", None).unwrap_err();
    assert!(matches!(err, Qwen35Error::Hub(_)), "{err:?}");
    // The configuration was found, so that the error is about the weights.
    let requests = requests.lock().map_err(|e| e.to_string())?;
    let weights = format!("{COMMIT}/model.safetensors");
    assert!(requests.contains(&weights), "{requests:?}");
    Ok(())
}

#[derive(Deserialize)]
struct Oracle {
    model_id: String,
    revision: String,
    cases: Vec<Case>,
}

/// Reference results of one prompt of the published model.
#[derive(Deserialize)]
struct Case {
    name: String,
    tools: Vec<Value>,
    prompt: String,
    prompt_ids: Vec<u32>,
    /// Most likely next token after each token of the prompt.
    next_ids: Vec<u32>,
    last_top_10: TopLogits,
    /// Greedy answer with its stop token.
    #[serde(default)]
    answer_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct TopLogits {
    ids: Vec<usize>,
    logits: Vec<f32>,
}

/// Runs one prompt token by token, then its answer, and counts the equal next tokens.
fn count_equal(model: &Qwen35Model, case: &Case) -> Result<usize, Qwen35Error> {
    let (name, answer) = (&case.name, &case.answer_ids);
    let mut state = model.new_state(case.prompt_ids.len() + answer.len())?;
    let (mut equal, mut last) = (0, Vec::new());
    assert_eq!(case.prompt_ids.len(), case.next_ids.len());
    for (i, (&id, &expected)) in case.prompt_ids.iter().zip(&case.next_ids).enumerate() {
        last.clear();
        last.extend_from_slice(model.forward(&[id], &mut state)?);
        let next = argmax(&last);
        equal += usize::from(next == expected);
        if next != expected {
            let gap = last[next as usize] - last[expected as usize];
            println!("{name}, position {i}: {next} instead of {expected}, logit gap {gap:e}");
        }
    }
    println!("{name}: {equal} of {} next tokens", case.next_ids.len());
    let top: Vec<f32> = case.last_top_10.ids.iter().map(|&id| last[id]).collect();
    let diff = max_abs_diff(&top, &case.last_top_10.logits);
    println!("{name}: last logits differ by at most {diff:e}");
    assert!(diff <= 1e-3, "{name}: {diff:e}");

    let mut next = argmax(&last);
    let mut generated = Vec::new();
    while generated.len() < answer.len() {
        generated.push(next);
        next = argmax(model.forward(&[next], &mut state)?);
    }
    assert_eq!(generated, *answer, "{name}");
    Ok(equal)
}

/// Takes minutes with `--release`, and far longer without.
#[test]
#[ignore = "requires local HF cache for Qwen/Qwen3.5-0.8B"]
fn published_model_agrees_with_the_reference() -> TestResult {
    let oracle: Oracle = serde_json::from_str(ORACLE_08B)?;
    let revision = Some(oracle.revision.as_str());
    let tokenizer = Qwen35Tokenizer::from_hub(&oracle.model_id, revision)?;
    let model = &Qwen35Model::from_hub(&oracle.model_id, revision)?;
    for case in &oracle.cases {
        assert_eq!(tokenizer.encode(&case.prompt)?, case.prompt_ids);
    }
    let results = std::thread::scope(|scope| {
        let run = |case| scope.spawn(move || count_equal(model, case));
        let threads: Vec<_> = oracle.cases.iter().map(run).collect();
        let results = threads.into_iter().map(|thread| thread.join());
        results.collect::<Vec<_>>()
    });
    let mut equal = 0;
    for result in results {
        equal += result.map_err(|_| "a prompt failed")??;
    }
    let total: usize = oracle.cases.iter().map(|case| case.next_ids.len()).sum();
    println!("{equal} of {total} next tokens agree");
    assert_eq!(total, 414);
    assert!(equal * 100 >= total * 99);

    // The answer, which equals the reference, is one valid call.
    let mut cases = oracle.cases.iter().filter(|case| !case.tools.is_empty());
    let case = cases.next().ok_or("no prompt with tools")?;
    let tools: Vec<_> = case.tools.iter().cloned().map(ToolDefinition).collect();
    let answer = tokenizer.decode(&case.answer_ids, true)?;
    let calls = parse_tool_calls(&answer, &tools)?.tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "move_base");
    let arguments = Value::from(calls[0].arguments.clone());
    assert_eq!(arguments, json!({"x": 1.5, "y": -0.4}));
    Ok(())
}

/// Median time of 11 runs in milliseconds, after one that does not count.
fn median_ms(mut run: impl FnMut() -> TestResult) -> TestResult<f64> {
    run()?;
    let mut times = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[5])
}

/// Prints the time of one token, and of its matrix products from bf16 and from `f32` storage.
#[test]
#[ignore = "measures time, with --release; requires local HF cache for Qwen/Qwen3.5-0.8B"]
fn time_of_one_token_with_bf16_and_f32_storage() -> TestResult {
    let oracle: Oracle = serde_json::from_str(ORACLE_08B)?;
    let (repo, revision) = (oracle.model_id.as_str(), Some(oracle.revision.as_str()));
    let model = Qwen35Model::from_hub(repo, revision)?;
    let mut state = model.new_state(16)?;
    let token = median_ms(|| {
        black_box(model.forward(&[846], &mut state)?);
        Ok(())
    })?;
    drop((model, state));

    // One token multiplies each matrix once; the embedding is also the output projection.
    let weights = Qwen35Weights::from_hub(&HubClient::new()?, repo, revision)?;
    let (mut packed, mut wide) = (Vec::new(), Vec::new());
    for name in weights.tensor_names() {
        let shape = &weights.tensor_info(name).ok_or("tensor")?.shape;
        if let [rows, cols] = shape[..]
            && name.starts_with("model.language_model.")
        {
            packed.push((Bf16Matrix::load(&weights, name, rows, cols)?, rows, cols));
            let mut data = vec![0.0f32; rows * cols];
            weights.read_f32_into(name, &mut data)?;
            wide.push((data, rows, cols));
        }
    }
    // Two products for the MLP input, one for its output, and four or five for the attention.
    assert_eq!(packed.len(), 1 + 24 * 3 + 18 * 5 + 6 * 4);
    let input = |cols: usize| (0..cols).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>();
    let mut out = vec![0.0; packed.iter().map(|m| m.1).max().unwrap_or(0)];
    let bf16 = median_ms(|| {
        for (matrix, rows, cols) in &packed {
            matrix.matvec(&input(*cols), &mut out[..*rows])?;
            black_box(&mut out);
        }
        Ok(())
    })?;
    let f32 = median_ms(|| {
        for (matrix, _, cols) in &wide {
            let x = input(*cols);
            for (out, row) in out.iter_mut().zip(matrix.chunks_exact(*cols)) {
                *out = row.iter().zip(&x).map(|(w, x)| w * x).sum();
            }
            black_box(&mut out);
        }
        Ok(())
    })?;
    println!("one token {token:.1} ms; its products: bf16 {bf16:.1} ms, f32 {f32:.1} ms");
    Ok(())
}
