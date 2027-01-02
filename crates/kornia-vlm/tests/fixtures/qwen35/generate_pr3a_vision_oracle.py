"""Generates a tiny Qwen3.5 vision checkpoint and reference values of the vision operations.

Writes `pr3a_tiny_vision.safetensors` and `pr3a_tiny_vision_oracle.json` for a tiny encoder with
random bf16 weights (fixed seed), and `pr3a_08b_vision_oracle.json` for the published 0.8B weights,
which are read from the local cache. The reference runs in f32 on the CPU.

Run from the repository root, in an environment with exactly the packages in `VERSIONS`:

    python crates/kornia-vlm/tests/fixtures/qwen35/generate_pr3a_vision_oracle.py [OUTPUT_DIR]

OUTPUT_DIR defaults to the directory of this script.
"""

import json
import sys
from pathlib import Path

import safetensors
import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers.activations import ACT2FN
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

VERSIONS = {"torch": "2.14.0+cu132", "transformers": "5.24.1", "safetensors": "0.8.0"}
SEED = 42
PREFIX = "model.visual."
PUBLISHED = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
TINY_PATCHES = 12
PUBLISHED_PATCHES = 24
# Only every n-th published value is saved; the step has no common factor with any size.
PUBLISHED_STEP = 101
# Channels, frames and patch side differ, so that exchanging two of them changes the kernel's shape.
# Rows and columns share the same size: only the non-symmetric values catch a swap of these two.
TINY_CONFIG = {
    "model_type": "qwen3_5_vision",
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
    "depth": 1,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_heads": 2,
    "in_channels": 1,
    "patch_size": 2,
    "temporal_patch_size": 3,
    "spatial_merge_size": 2,
    "num_position_embeddings": 25,
    "out_hidden_size": 8,
}


def shortest(tensor, step=1):
    """Values of an f32 tensor with the fewest digits that identify them."""
    assert tensor.dtype == torch.float32
    return [float(str(value)) for value in tensor.flatten()[::step].numpy()]


def ramp(length):
    """Values in [-1, 1) that every f32 implementation computes exactly."""
    return ((torch.arange(length) * 37) % 256).float() / 128 - 1


def build_model(config, state=None):
    """Builds the reference encoder in f32, with random bf16 weights unless `state` is given."""
    model = Qwen3_5VisionModel(Qwen3_5VisionConfig(**config)).eval()
    if state is None:
        state = {k: (0.2 * torch.randn_like(v)).bfloat16() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.float()
    dtypes = {param.dtype for param in model.parameters()}
    if dtypes != {torch.float32}:
        sys.exit(f"the reference must run in f32, found {dtypes}")
    return model, state


def probes(model, patches, step=1):
    """Embeds `ramp` pixels and merges the embeddings, without the layers in between."""
    config = model.config
    side = config.patch_size
    pixels = ramp(patches * config.in_channels * config.temporal_patch_size * side * side)
    embedded = model.patch_embed(pixels.view(patches, -1))
    return {
        "patch_embed": shortest(embedded, step),
        "merged": shortest(model.merger(embedded), step),
    }


@torch.no_grad()
def main():
    """Writes the three fixtures after checking the package versions."""
    found = {module.__name__: module.__version__ for module in (torch, transformers, safetensors)}
    if found != VERSIONS:
        sys.exit(f"expected {VERSIONS}, found {found}")
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

    torch.manual_seed(SEED)
    model, state = build_model(TINY_CONFIG)
    x = torch.cat([torch.linspace(-12, 12, 193), torch.tensor([-1e10, -1e-7, 0, 1e-7, 1e10])])
    norm_input = 3 * ramp(TINY_CONFIG["hidden_size"]) + 0.5
    oracle = {
        "vision_config": TINY_CONFIG,
        "gelu_input": shortest(x),
        "gelu_tanh": shortest(ACT2FN["gelu_pytorch_tanh"](x)),
        "gelu_exact": shortest(model.merger.act_fn(x)),
        "norm_input": shortest(norm_input),
        "norm_output": shortest(model.merger.norm(norm_input)),
    }
    oracle |= probes(model, TINY_PATCHES)
    used = ("patch_embed.", "merger.")
    stored = {PREFIX + k: v.contiguous() for k, v in state.items() if k.startswith(used)}
    save_file(stored, out_dir / "pr3a_tiny_vision.safetensors")
    (out_dir / "pr3a_tiny_vision_oracle.json").write_text(json.dumps(oracle) + "\n")

    repo_id, revision = PUBLISHED
    snapshot = Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
    config = json.loads((snapshot / "config.json").read_text())["vision_config"]
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state |= {
            name.removeprefix(PREFIX): tensor
            for name, tensor in load_file(snapshot / shard).items()
            if name.startswith(PREFIX)
        }
    model, _ = build_model(config, state)
    oracle = {"revision": revision, "patches": PUBLISHED_PATCHES, "step": PUBLISHED_STEP}
    oracle |= probes(model, PUBLISHED_PATCHES, PUBLISHED_STEP)
    (out_dir / "pr3a_08b_vision_oracle.json").write_text(json.dumps(oracle) + "\n")


if __name__ == "__main__":
    main()
