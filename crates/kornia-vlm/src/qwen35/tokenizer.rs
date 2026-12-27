use std::path::Path;

use serde_json::{Map, Value};
use tokenizers::{DecodeOptions, Tokenizer};

use super::io_error;
use super::Qwen35Error::{self, InvalidChatInput, InvalidToolCall};
use crate::{encode::encode_ids, hub::HubClient};

const TOOLS_HEADER: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_FOOTER: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the \
following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n\
<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is \
the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n\
</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an \
inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- \
Required parameters MUST be specified\n- You may provide optional reasoning for your function call \
in natural language BEFORE the function call, but NOT after\n- If there is no function call \
available, answer the question like normal with your current knowledge and do not tell the user \
about function calls\n</IMPORTANT>";

/// Author of a [`Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions for the whole chat; only the first message may have this role.
    System,
    /// The person or program asking.
    User,
    /// The model.
    Assistant,
    /// Result of a tool call.
    Tool,
}

/// Piece of the content of a [`Message`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentPart {
    /// Text, inserted as is.
    Text(String),
    /// Position of an image, written as a single placeholder token.
    Image,
    /// Position of a video, written as a single placeholder token.
    Video,
}

/// Turn of a chat.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Message {
    /// Author.
    pub role: Role,
    /// Parts, joined without a separator.
    pub content: Vec<ContentPart>,
    /// Reasoning of an assistant turn; `None` takes it from a `<think>` block in the content.
    pub reasoning_content: Option<String>,
    /// Calls made by an assistant turn; ignored for other roles.
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// Creates a text message; add images, videos, reasoning or tool calls through its fields.
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }
}

/// JSON description of a function the model may call, written to the prompt in its key order:
/// `{"type": "function", "function": {"name": .., "description": .., "parameters": ..}}`.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition(pub Value);

/// Function call made by the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Function name.
    pub name: String,
    /// Argument values by parameter name, in call order.
    pub arguments: Map<String, Value>,
}

/// Completion split by [`parse_tool_calls`].
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct ParsedOutput {
    /// Text outside the reasoning and the tool calls, trimmed.
    pub content: String,
    /// Trimmed reasoning; `None` when absent or empty.
    pub reasoning_content: Option<String>,
    /// Calls in the order they were made.
    pub tool_calls: Vec<ToolCall>,
}

/// Options of [`Qwen35Tokenizer::format_chat`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChatTemplateOptions {
    /// Lets the model reason before it answers; `false` by default.
    pub enable_thinking: bool,
    /// Ends the prompt with the start of an assistant turn; `true` by default.
    pub add_generation_prompt: bool,
    /// Numbers the images and videos, as in `Picture 1: `; `false` by default.
    pub add_vision_id: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            enable_thinking: false,
            add_generation_prompt: true,
            add_vision_id: false,
        }
    }
}

/// Tokenizer and chat format of the Qwen3.5 checkpoints.
#[derive(Clone)]
pub struct Qwen35Tokenizer {
    tokenizer: Tokenizer,
    stop: [u32; 2],
}

impl std::fmt::Debug for Qwen35Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen35Tokenizer").finish_non_exhaustive()
    }
}

impl Qwen35Tokenizer {
    /// Reads `tokenizer.json` from a checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Io`], or [`Qwen35Error::Tokenizer`] if the file is not usable.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Qwen35Error> {
        let path = &dir.as_ref().join("tokenizer.json");
        let json = std::fs::read(path).map_err(io_error(path))?;
        let tokenizer = tokenizers::from_bytes(json).map_err(Qwen35Error::Tokenizer)?;
        let id = |name: &str| {
            let token = format!("<|{name}|>");
            let missing = || Qwen35Error::Tokenizer(format!("missing token {token}").into());
            tokenizer.token_to_id(&token).ok_or_else(missing)
        };
        let required = [
            "im_start",
            "vision_start",
            "vision_end",
            "image_pad",
            "video_pad",
        ];
        required.iter().try_for_each(|name| id(name).map(drop))?;
        let stop = [id("im_end")?, id("endoftext")?];
        Ok(Self { tokenizer, stop })
    }

    /// Loads the tokenizer of a Hub repository, from the local cache when present.
    /// `revision` is a branch, tag or commit; `None` is the default branch.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Hub`] if the file cannot be resolved, or as [`Self::from_dir`].
    pub fn from_hub(repo_id: &str, revision: Option<&str>) -> Result<Self, Qwen35Error> {
        let path = HubClient::new()?.download_file(repo_id, "tokenizer.json", revision)?;
        Self::from_dir(path.parent().unwrap_or(&path))
    }

    /// Ids that end a generation: end of turn, which ends chat answers, then end of text.
    pub fn stop_token_ids(&self) -> [u32; 2] {
        self.stop
    }

    /// Encodes text; special tokens spelled out in it map to their own id.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Tokenizer`] if the text cannot be encoded.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Qwen35Error> {
        encode_ids(&self.tokenizer, text, false).map_err(Qwen35Error::Tokenizer)
    }

    /// Decodes ids, dropping the special tokens if `skip_special_tokens` is set.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen35Error::Tokenizer`] if the ids cannot be decoded.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, Qwen35Error> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        (self.tokenizer.decode(ids, &options)).map_err(Qwen35Error::Tokenizer)
    }

    /// Formats a chat as a prompt, with reasoning only in assistant turns after the last user query.
    /// Text is not escaped, so special tokens in untrusted messages can forge turns.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidChatInput`] without a user query, or if a system turn is not first or text.
    pub fn format_chat(
        messages: &[Message],
        tools: &[ToolDefinition],
        options: &ChatTemplateOptions,
    ) -> Result<String, Qwen35Error> {
        let is_text = |part: &ContentPart| matches!(part, ContentPart::Text(_));
        let media = |label: &str, kind: &str, count: &mut u32| {
            *count += 1;
            let id = when(options.add_vision_id, &format!("{label} {count}: ")).to_string();
            format!("{id}<|vision_start|><|{kind}_pad|><|vision_end|>")
        };
        let (mut images, mut videos, mut contents) = (0, 0, Vec::new());
        for (i, message) in messages.iter().enumerate() {
            if message.role == Role::System && (i > 0 || !message.content.iter().all(is_text)) {
                return Err(InvalidChatInput("misplaced or non-text system turn".into()));
            }
            let parts = message.content.iter().map(|part| match part {
                ContentPart::Text(text) => text.clone(),
                ContentPart::Image => media("Picture", "image", &mut images),
                ContentPart::Video => media("Video", "video", &mut videos),
            });
            contents.push(parts.collect::<String>().trim().to_string());
        }
        let reply = |s: &str| s.starts_with("<tool_response>") && s.ends_with("</tool_response>");
        let is_query = |(m, s): (&Message, &String)| m.role == Role::User && !reply(s);
        let last_query = messages.iter().zip(&contents).rposition(is_query);
        let last_query = last_query.ok_or_else(|| InvalidChatInput("no user query".into()))?;
        let (has_system, has_tools) = (messages[0].role == Role::System, !tools.is_empty());
        let tools: String = tools.iter().map(|t| format!("\n{}", json(&t.0))).collect();
        let tools = format!("{TOOLS_HEADER}{tools}{TOOLS_FOOTER}\n\n");
        let system = when(has_tools, &tools).to_string() + when(has_system, &contents[0]);
        let system = format!("<|im_start|>system\n{}<|im_end|>\n", system.trim_end());
        let mut out = when(has_system || has_tools, &system).to_string();
        // Consecutive tool results share one user turn.
        let is_tool = |i: usize| messages.get(i).is_some_and(|m| m.role == Role::Tool);
        for (i, (message, content)) in messages.iter().zip(&contents).enumerate() {
            out += &match message.role {
                Role::System => continue,
                Role::User => format!("<|im_start|>user\n{content}<|im_end|>\n"),
                Role::Assistant => assistant_turn(message, content, i > last_query),
                Role::Tool => {
                    let start = when(i > 0 && !is_tool(i - 1), "<|im_start|>user");
                    let end = when(!is_tool(i + 1), "<|im_end|>\n");
                    format!("{start}\n<tool_response>\n{content}\n</tool_response>{end}")
                }
            };
        }
        let thought = when(!options.enable_thinking, "\n</think>\n\n");
        let answer = format!("<|im_start|>assistant\n<think>\n{thought}");
        Ok(out + when(options.add_generation_prompt, &answer))
    }
}

fn when(condition: bool, text: &str) -> &str {
    if condition {
        text
    } else {
        ""
    }
}

fn assistant_turn(message: &Message, mut content: &str, keep_reasoning: bool) -> String {
    let mut reasoning = message.reasoning_content.as_deref();
    if let (None, Some((head, tail))) = (reasoning, content.split_once("</think>")) {
        reasoning = head.rsplit("<think>").next();
        content = (tail.rsplit("</think>").next().unwrap_or(tail)).trim_start_matches('\n');
    }
    let thought = format!("<think>\n{}\n</think>\n\n", reasoning.unwrap_or("").trim());
    let thought = when(keep_reasoning, &thought);
    let calls: Vec<String> = message.tool_calls.iter().map(format_call).collect();
    let gap = when(!calls.is_empty() && !content.trim().is_empty(), "\n\n");
    let calls = calls.join("\n");
    format!("<|im_start|>assistant\n{thought}{content}{gap}{calls}<|im_end|>\n")
}

fn format_call(call: &ToolCall) -> String {
    let mut out = format!("<tool_call>\n<function={}>\n", call.name);
    for (name, value) in &call.arguments {
        let value = match value {
            Value::Null => "None".to_string(),
            Value::Bool(flag) => if *flag { "True" } else { "False" }.to_string(),
            Value::String(text) => text.clone(),
            value => json(value),
        };
        out += &format!("<parameter={name}>\n{value}\n</parameter>\n");
    }
    out + "</function>\n</tool_call>"
}

/// Formats JSON with a space after `,` and `:`, and numbers below 1e-4 as `1e-05`.
pub(super) fn json(value: &Value) -> String {
    let join = |items: Vec<String>| items.join(", ");
    match value {
        Value::Array(items) => format!("[{}]", join(items.iter().map(json).collect())),
        Value::Object(fields) => {
            let field = |(k, v): (&String, _)| format!("{}: {}", Value::from(k.as_str()), json(v));
            format!("{{{}}}", join(fields.iter().map(field).collect()))
        }
        Value::Number(number) if number.as_f64().is_some_and(|x| x != 0.0 && x.abs() < 1e-4) => {
            let text = format!("{:e}", number.as_f64().unwrap_or_default());
            let (digits, exponent) = text.split_once("e-").unwrap_or((&text, ""));
            format!("{digits}e-{exponent:0>2}")
        }
        scalar => scalar.to_string(),
    }
}

/// Splits a completion into reasoning, text and tool calls.
/// The reasoning may lack its `<think>` tag, which ends a thinking prompt; prepend it if drafts may
/// leave calls open. Text without `</think>` is returned as content only when it does not start with
/// `<think>` (an unclosed leading `<think>` returns [`Qwen35Error::InvalidToolCall`]), and a doubled
/// leading `<think>` before `</think>` is accepted because callers may prepend one.
///
/// `tools` are the definitions the prompt was formatted with, each with or without its `"function"`
/// wrapper. They decide how the values are read, and do not restrict which functions may be called:
///
/// - A parameter that the called function declares as exactly `"type": "string"` keeps its text as a
///   string, so `1.10`, `123`, `true` and `None` are not converted.
/// - Any other value is read as JSON, even if meant as a string (`1.10` becomes the number 1.1), then
///   as `True`, `False` or `None`, else as a string, like integers over 64 bits (nested ones are
///   floats). This covers other types, lists of types such as `["string", "null"]`, functions and
///   parameters that `tools` does not describe, and empty `tools`.
///
/// # Errors
///
/// Returns [`Qwen35Error::InvalidToolCall`] on a malformed, unclosed or repeated tag, or a value that
/// contains `<parameter=` or `</function>`.
pub fn parse_tool_calls(text: &str, tools: &[ToolDefinition]) -> Result<ParsedOutput, Qwen35Error> {
    // Without an opening tag, a `</think>` in a parameter value of an unclosed call belongs to it.
    let is_thought = |head: &str| {
        let (mut call, mut rest) = ("", head);
        while let Some((_, next)) = rest.split_once("<tool_call>") {
            let open = split_tag(next, "<function=", ">").map_or(("", next), |_| (next, ""));
            (call, rest) = parse_call(next, tools, &mut Vec::new()).map_or(open, |rest| ("", rest));
        }
        head.trim_start().starts_with("<think>")
            || call.rfind("<parameter=") <= call.rfind("</parameter>")
    };
    let split = text.split_once("</think>").filter(|(t, _)| is_thought(t));
    let (reasoning, mut rest) = split.unwrap_or(("", text));
    let reasoning = reasoning.trim().trim_start_matches("<think>").trim();
    let mut out = ParsedOutput::default();
    while let Some((before, call)) = rest.split_once("<tool_call>") {
        out.content += before;
        rest = parse_call(call, tools, &mut out.tool_calls)?;
    }
    out.content = (out.content + rest).trim().to_string();
    let has_end_tag = out.content.contains("</tool_call>") || out.content.contains("</think>");
    if has_end_tag || out.content.starts_with("<think>") {
        return Err(InvalidToolCall("unmatched reasoning or call tag".into()));
    }
    out.reasoning_content = (!reasoning.is_empty()).then(|| reasoning.to_string());
    Ok(out)
}

/// Adds the call after a `<tool_call>` tag to `calls` and returns the text after its closing tag.
fn parse_call<'a>(
    text: &'a str,
    tools: &[ToolDefinition],
    calls: &mut Vec<ToolCall>,
) -> Result<&'a str, Qwen35Error> {
    let (name, mut rest) = split_tag(text, "<function=", ">")?;
    let (name, mut arguments) = (name.to_string(), Map::new());
    while let Ok((key, body)) = split_tag(rest, "<parameter=", ">") {
        let (raw, after) = body.split_once("</parameter>").unwrap_or((body, ""));
        if after.is_empty() || raw.contains("<parameter=") || raw.contains("</function>") {
            return Err(InvalidToolCall(format!("parameter {key} is not closed")));
        }
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let value = if is_string_parameter(tools, &name, key) {
            Value::from(raw)
        } else {
            parse_value(raw)
        };
        if arguments.insert(key.to_string(), value).is_some() {
            return Err(InvalidToolCall(format!("parameter {key} is repeated")));
        }
        rest = after;
    }
    calls.push(ToolCall { name, arguments });
    Ok(split_tag(split_tag(rest, "</function>", "")?.1, "</tool_call>", "")?.1)
}

/// Whether `tools` declare parameter `key` of `function` as exactly `"type": "string"`.
fn is_string_parameter(tools: &[ToolDefinition], function: &str, key: &str) -> bool {
    tools.iter().any(|tool| {
        let schema = tool.0.get("function").unwrap_or(&tool.0);
        // Indexing a missing field gives null, so an incomplete schema declares nothing.
        schema["name"] == function && schema["parameters"]["properties"][key]["type"] == "string"
    })
}

/// Reads a parameter value as JSON, then as a Python literal, else as a string.
fn parse_value(raw: &str) -> Value {
    // An integer that JSON can only hold as a rounded float stays a string.
    let is_exact = |v: &Value| !v.is_f64() || *v == -0.0 || raw.contains(['.', 'e', 'E']);
    let value = serde_json::from_str(raw).ok().filter(is_exact);
    value.unwrap_or_else(|| match raw {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => Value::from(raw),
    })
}

/// Skips whitespace and `tag`, and splits the rest after a name that is followed by `end`.
fn split_tag<'a>(text: &'a str, tag: &str, end: &str) -> Result<(&'a str, &'a str), Qwen35Error> {
    let rest = text.trim_start().strip_prefix(tag);
    let ok = |s: &str| s.is_empty() == end.is_empty() && s.trim() == s && !s.contains(['<', '\n']);
    let parts = rest.and_then(|s| s.split_once(end)).filter(|p| ok(p.0));
    parts.ok_or_else(|| InvalidToolCall(format!("expected {tag}")))
}
