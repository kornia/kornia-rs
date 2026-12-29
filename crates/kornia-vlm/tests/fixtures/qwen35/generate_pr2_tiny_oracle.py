"""Generates the tiny Qwen3.5 checkpoint and the reference activations of its text decoder.

Writes `pr2_tiny_config.json`, `pr2_tiny_model.safetensors` and `pr2_tiny_oracle.json`. The
weights are random (fixed seed) and stored in bf16 except for the f32 tensors that the published
checkpoints also store in f32. The reference runs in f32 on the CPU: a five token prefill, then one
cached decode step. As text tokens have equal temporal, height and width positions, the rotary
embedding is also saved on its own at positions that differ.

Run from the repository root, in an environment with exactly the packages in `VERSIONS`:

    python crates/kornia-vlm/tests/fixtures/qwen35/generate_pr2_tiny_oracle.py [OUTPUT_DIR]

OUTPUT_DIR defaults to the directory of this script.
"""

import json
import sys
from pathlib import Path

import safetensors
import torch
import transformers
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    apply_rotary_pos_emb,
)

VERSIONS = {"torch": "2.14.0+cu132", "transformers": "5.24.1", "safetensors": "0.8.0"}
SEED = 42
PROMPT_IDS = [5, 12, 3, 27, 19]
DECODE_ID = 11
# Temporal, height and width positions; the large ones show how the frequencies are rounded.
ROPE_POSITIONS = {"small_3d": [2, 5, 9], "large_3d": [4096, 123, 262143]}
CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": True,
    "image_token_id": 28,
    "video_token_id": 29,
    "vision_start_token_id": 30,
    "vision_end_token_id": 31,
    "text_config": {
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "mlp_only_layers": [],
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "tie_word_embeddings": True,
        "use_cache": True,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
    },
    "vision_config": {
        "model_type": "qwen3_5_vision",
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 16,
        "out_hidden_size": 16,
    },
}


def seed_weights(model):
    """Fills the text decoder with random weights and returns the tensors to store."""
    stored = {}
    for name, param in model.named_parameters():
        if not name.startswith("model.language_model."):
            continue
        if name.endswith("linear_attn.A_log"):
            param.uniform_(-1.0, 1.0)
            dtype = torch.float32
        elif name.endswith("linear_attn.norm.weight"):
            param.copy_(1.0 + 0.2 * torch.randn_like(param))
            dtype = torch.float32
        else:
            # Nonzero norm weights, so that a wrong offset or scale changes the output.
            param.copy_(0.2 * torch.randn_like(param))
            dtype = torch.bfloat16
        stored[name] = param.detach().to(dtype).contiguous().clone()
        param.copy_(stored[name])
    model.lm_head.weight.copy_(model.model.language_model.embed_tokens.weight)
    return stored


def register_probes(text_model, captured):
    """Records in `captured` the outputs, and for whole layers the inputs, of the probed modules."""

    def probe(name, module, with_input=False):
        def hook(_module, inputs, output):
            if with_input:
                captured[f"{name}_in"] = inputs[0][0].tolist()
            output = output[0] if isinstance(output, tuple) else output
            captured[name] = output[0].tolist()

        module.register_forward_hook(hook)

    first, last = text_model.layers[0], text_model.layers[3]
    probe("layer_0", first, with_input=True)
    probe("layer_0_input_norm", first.input_layernorm)
    probe("layer_0_linear_attn", first.linear_attn)
    probe("layer_3", last, with_input=True)
    probe("layer_3_input_norm", last.input_layernorm)
    probe("layer_3_self_attn", last.self_attn)
    probe("layer_3_mlp", last.mlp)
    probe("final_norm", text_model.norm)


def rope_outputs(rotary_emb, head_dim):
    """Rotates one fixed head by each of `ROPE_POSITIONS`."""
    values = [1.0 + 0.25 * (i % 7) for i in range(head_dim)]
    head = torch.tensor(values).view(1, 1, 1, head_dim)
    outputs = {"input": values}
    for name, pos_thw in ROPE_POSITIONS.items():
        cos, sin = rotary_emb(head, torch.tensor(pos_thw).view(3, 1, 1))
        rotated, _ = apply_rotary_pos_emb(head, head, cos, sin)
        outputs[name] = {"pos_thw": pos_thw, "output": rotated.flatten().tolist()}
    return outputs


@torch.no_grad()
def main():
    found = {module.__name__: module.__version__ for module in (torch, transformers, safetensors)}
    if found != VERSIONS:
        sys.exit(f"expected {VERSIONS}, found {found}")
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

    config_json = json.dumps(CONFIG, indent=2) + "\n"
    torch.manual_seed(SEED)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(**CONFIG)).eval()
    model.config._attn_implementation = "eager"
    model.config.text_config._attn_implementation = "eager"
    stored = seed_weights(model)

    # The config dtype builds the text model in bf16: without this the reference would run in bf16.
    model.float()
    text_model = model.model.language_model
    dtypes = {param.dtype for param in text_model.parameters()}
    if dtypes != {torch.float32}:
        sys.exit(f"the reference must run in f32, found {dtypes}")

    captured = {}
    register_probes(text_model, captured)
    prefill = model(input_ids=torch.tensor([PROMPT_IDS]), use_cache=True)
    prefill_probes = dict(captured)
    decode = model(input_ids=torch.tensor([[DECODE_ID]]), use_cache=True, cache=prefill.cache)

    rope = rope_outputs(text_model.rotary_emb, CONFIG["text_config"]["head_dim"])

    oracle = {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "attn_implementation": "eager",
        "compute_dtype": "float32",
        "num_saved_tensors": len(stored),
        "prompt_ids": PROMPT_IDS,
        "decode_id": DECODE_ID,
        "rope": rope,
        "prefill": {"probes": prefill_probes, "logits": prefill.logits[0].tolist()},
        "decode_step_1": {"probes": captured, "logits": decode.logits[0, 0].tolist()},
    }
    (out_dir / "pr2_tiny_config.json").write_text(config_json)
    save_file(stored, out_dir / "pr2_tiny_model.safetensors")
    (out_dir / "pr2_tiny_oracle.json").write_text(json.dumps(oracle) + "\n")


if __name__ == "__main__":
    main()
