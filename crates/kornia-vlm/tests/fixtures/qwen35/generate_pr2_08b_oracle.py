"""Generates the reference next tokens of the published Qwen3.5-0.8B on fixed prompts.

Writes `pr2_08b_oracle.json`. The reference runs in f32 with eager attention at the pinned commit
`REVISION`. For each prompt it saves the most likely next token at every position and the ten
largest logits after the last one; for the prompts in `ANSWERS` also a greedy answer up to and
including its stop token.

Run from the repository root, in an environment with exactly the packages in `VERSIONS`. It uses
the GPU if there is one, and downloads the checkpoint unless it is cached:

    python crates/kornia-vlm/tests/fixtures/qwen35/generate_pr2_08b_oracle.py [OUTPUT_DIR]

OUTPUT_DIR defaults to the directory of this script.
"""

import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

VERSIONS = {"torch": "2.14.0+cu132", "transformers": "5.24.1"}
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
# End of turn and end of text.
STOP_IDS = [248046, 248044]
MOVE_BASE = {
    "type": "function",
    "function": {
        "name": "move_base",
        "description": "Move robot to target 2D coordinates in meters.",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"],
        },
    },
}


def user(text):
    return {"role": "user", "content": text}


# Name, messages and tools of each prompt.
PROMPTS = [
    ("arithmetic", [user("What is 2 + 2? Answer with just the number.")], []),
    (
        "robotics_kinematics",
        [
            user(
                "A differential-drive robot moves forward at 0.5 m/s for 6 seconds. "
                "How many meters does it travel? Answer concisely."
            )
        ],
        [],
    ),
    (
        "robotics_tool_call",
        [user("Move the robot to x=1.5 meters and y=-0.4 meters.")],
        [MOVE_BASE],
    ),
    (
        "multi_turn_chat",
        [
            user("Name the capital of Japan."),
            {"role": "assistant", "content": "Tokyo."},
            user("What country is Kyoto in? Answer in one word."),
        ],
        [],
    ),
]
# Largest length of the greedy answer to a prompt.
ANSWERS = {"arithmetic": 16, "robotics_tool_call": 48}


@torch.no_grad()
def run_case(model, tokenizer, name, messages, tools):
    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    inputs = torch.tensor([ids], device=model.device)
    logits = model(input_ids=inputs, use_cache=False).logits[0].float().cpu()
    top = torch.topk(logits[-1], 10)
    case = {
        "name": name,
        "tools": tools,
        "prompt": prompt,
        "prompt_ids": ids,
        "next_ids": logits.argmax(dim=-1).tolist(),
        "last_top_10": {"ids": top.indices.tolist(), "logits": top.values.tolist()},
    }
    if name in ANSWERS:
        output = model.generate(
            input_ids=inputs,
            do_sample=False,
            max_new_tokens=ANSWERS[name],
            eos_token_id=STOP_IDS,
        )
        case["answer_ids"] = output[0, len(ids) :].tolist()
    return case


def main():
    found = {module.__name__: module.__version__ for module in (torch, transformers)}
    if found != VERSIONS:
        sys.exit(f"expected {VERSIONS}, found {found}")
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

    # Reduced precision would change the reference on some GPUs.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    oracle = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "attn_implementation": "eager",
        "compute_dtype": "float32",
        "cases": [run_case(model, tokenizer, *prompt) for prompt in PROMPTS],
    }
    (out_dir / "pr2_08b_oracle.json").write_text(json.dumps(oracle) + "\n")


if __name__ == "__main__":
    main()
