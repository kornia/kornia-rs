Example showing how to run a SigLIP2 vision encoder exported to ONNX using ONNX Runtime and `kornia::imgproc::preprocess::Preprocessor`.

This example targets single-input, fixed-resolution SigLIP2 vision exports with `f32` outputs (not NaFlex exports requiring `pixel_attention_mask` and `spatial_shapes`, nor `f16`/`bf16` outputs).

Note on preprocessing parity: reference SigLIP2 bilinear downscaling is antialiased, whereas Kornia's bilinear resize in `Preprocessor` is not, so downscaled outputs are not identical to the reference implementation.

Download the ONNX Runtime shared library from the [onnxruntime releases page](https://github.com/microsoft/onnxruntime/releases) and extract it.

Set the path to your ONNX Runtime shared library:

```bash
export ORT_DYLIB_PATH=/path/to/onnxruntime/lib/libonnxruntime.so  # or .dylib on macOS
```

Download `onnx/vision_model.onnx` from [onnx-community/siglip2-base-patch16-224-ONNX](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX), then run the example:

```bash
cargo run -p onnx_siglip2 -- \
  --image-path img.jpg \
  --model-path vision_model.onnx \
  --ort-dylib-path "$ORT_DYLIB_PATH"
```

Optional flags:

- `--image-size 384` to match checkpoints exported at a different square resolution (default: `224`).
- `--input-name pixel_values` to override the input tensor name (defaults to the model's first input).

Run the offline preprocessing unit tests without model weights or an ONNX Runtime dylib:

```bash
cargo test -p onnx_siglip2
```
