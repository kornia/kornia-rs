//! Checks chat prompts and token ids against reference values.

use std::error::Error;

use kornia_vlm::qwen35::{
    ChatTemplateOptions, ContentPart, Message, Qwen35Tokenizer, Role, ToolCall, ToolDefinition,
};
use serde_json::Value;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const GOLDEN: &str = include_str!("fixtures/qwen35/pr1_golden.json");
const CASES: usize = 9;

fn list(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn text(value: &Value) -> TestResult<String> {
    Ok(value.as_str().ok_or("expected a string")?.to_string())
}

fn message_from_json(json: &Value) -> TestResult<Message> {
    let role = match json["role"].as_str() {
        Some("system") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        other => return Err(format!("unknown role {other:?}").into()),
    };
    let mut message = Message::new(role, json["content"].as_str().unwrap_or_default());
    if json["content"].is_array() {
        message.content.clear();
        for part in list(&json["content"]) {
            message.content.push(match part["type"].as_str() {
                Some("text") => ContentPart::Text(text(&part["text"])?),
                Some("image") => ContentPart::Image,
                Some("video") => ContentPart::Video,
                other => return Err(format!("unknown part {other:?}").into()),
            });
        }
    }
    message.reasoning_content = json["reasoning_content"].as_str().map(str::to_string);
    for call in list(&json["tool_calls"]) {
        let function = &call["function"];
        message.tool_calls.push(ToolCall {
            name: text(&function["name"])?,
            arguments: function["arguments"].as_object().ok_or("object")?.clone(),
        });
    }
    Ok(message)
}

/// Name, formatted prompt and reference case of every golden case.
fn formatted_cases(golden: &Value) -> TestResult<Vec<(String, String, &Value)>> {
    let cases = list(&golden["cases"]);
    assert_eq!(cases.len(), CASES);
    let format = |case| -> TestResult<(String, String, &Value)> {
        let case: &Value = case;
        let messages = list(&case["messages"]).iter().map(message_from_json);
        let messages = messages.collect::<TestResult<Vec<_>>>()?;
        let tools = list(&case["tools"]).iter().cloned().map(ToolDefinition);
        let mut options = ChatTemplateOptions::default();
        options.enable_thinking = case["enable_thinking"].as_bool().ok_or("bool")?;
        options.add_generation_prompt = case["add_generation_prompt"].as_bool().ok_or("bool")?;
        options.add_vision_id = case["add_vision_id"].as_bool().ok_or("bool")?;
        let prompt = Qwen35Tokenizer::format_chat(&messages, &tools.collect::<Vec<_>>(), &options)?;
        Ok((text(&case["name"])?, prompt, case))
    };
    cases.iter().map(format).collect()
}

#[test]
fn prompts_match_the_reference_bytes() -> TestResult {
    let golden: Value = serde_json::from_str(GOLDEN)?;
    for (name, prompt, case) in formatted_cases(&golden)? {
        assert_eq!(prompt, text(&case["expected_prompt"])?, "{name}");
    }
    Ok(())
}

#[test]
#[ignore = "requires local HF cache for Qwen/Qwen3.5-0.8B"]
fn token_ids_match_the_reference() -> TestResult {
    let golden: Value = serde_json::from_str(GOLDEN)?;
    let tokenizer = Qwen35Tokenizer::from_hub("Qwen/Qwen3.5-0.8B", None)?;
    for (name, prompt, case) in formatted_cases(&golden)? {
        let expected: Vec<u32> = serde_json::from_value(case["expected_token_ids"].clone())?;
        assert_eq!(tokenizer.encode(&prompt)?, expected, "{name}");
        assert_eq!(tokenizer.decode(&expected, false)?, prompt, "{name}");
        println!("{name}: {} token ids match", expected.len());
    }

    let ids = &golden["special_token_ids"];
    for (name, token) in [
        ("eos", "<|im_end|>"),
        ("pad", "<|endoftext|>"),
        ("im_start", "<|im_start|>"),
        ("im_end", "<|im_end|>"),
        ("vision_start", "<|vision_start|>"),
        ("vision_end", "<|vision_end|>"),
        ("image_pad", "<|image_pad|>"),
        ("video_pad", "<|video_pad|>"),
    ] {
        let id = tokenizer.encode(token)?;
        assert_eq!(
            serde_json::to_value(id)?,
            Value::from([ids[name].clone()].to_vec()),
            "{name}"
        );
    }
    assert_eq!(tokenizer.stop_token_ids(), [248046, 248044]);

    // The reasoning and tool call tags are not special, so an answer keeps them.
    let answer =
        "<think>\nwhy é😀\n</think>\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>";
    let ids = tokenizer.encode(&format!("{answer}<|im_end|>"))?;
    assert_eq!(tokenizer.decode(&ids, true)?, answer);
    assert_eq!(
        tokenizer.decode(&ids, false)?,
        format!("{answer}<|im_end|>")
    );
    Ok(())
}
