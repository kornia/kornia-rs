Example showing how to run a SigLIP2 vision encoder exported to ONNX using ONNX Runtime and Kornia image preprocessing.

This example targets single-input, fixed-resolution SigLIP2 vision exports with `f32` outputs (not NaFlex exports requiring `pixel_attention_mask` and `spatial_shapes`, nor `f16`/`bf16` outputs).

Download the ONNX Runtime shared library from the [onnxruntime releases page](https://github.com/microsoft/onnxruntime/releases) and extract it.

Set the path to your ONNX Runtime shared library:

```bash
export ORT_DYLIB_PATH=/path/to/onnxruntime/lib/libonnxruntime.so  # or .dylib on macOS
```

Export or obtain a SigLIP2 vision ONNX model (for example `google/siglip2-base-patch16-224` vision tower), then run the example:

```bash
cargo run -p onnx_siglip2 -- \
  --image-path img.jpg \
  --model-path siglip2_vision.onnx \
  --ort-dylib-path "$ORT_DYLIB_PATH"
```

Optional flags:

- `--image-size 384` to match checkpoints exported at a different square resolution (default: `224`).
- `--input-name pixel_values` to override the input tensor name (defaults to the model's first input).

Run the offline preprocessing unit tests without model weights or an ONNX Runtime dylib:

```bash
cargo test -p onnx_siglip2
```
