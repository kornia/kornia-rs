Example showing how to use ONNX models with OnnxRuntime for RTDETR.

Download the onnxruntime dylib from the [onnxruntime releases page](https://github.com/microsoft/onnxruntime/releases) and extract it.
The `ort` crate used here (2.0.0-rc.11) loads onnxruntime 1.23 at runtime.

Export first the path to the onnxruntime dylib:

```bash
export ORT_DYLIB_PATH=/path/to/onnxruntime/lib/libonnxruntime.so
```

The model takes an `input` tensor `[N, 3, H, W]` (RGB scaled to `[0, 1]`) and returns an `output` tensor `[N, 300, 6]` of `[label, score, x, y, w, h]`.
The kornia RT-DETR exports in <https://huggingface.co/kornia/ONNX_models/tree/main/models> have this layout, e.g. `kornia.models.detection.rtdetr_r18vd_640x640.onnx` for 640x640 images.

Then run the example:

```bash
cargo run -p onnx -- --image-path img.jpg --model-path rtdetr.onnx --ort-dylib-path $ORT_DYLIB_PATH
```

Options:

- `--device cpu|cuda`: execution provider (default `cpu`).
- `--num-iterations N`: number of timed inference runs (default 1).
- `--warmup N`: number of untimed runs before the timed ones (default 1).

Only `model.run` is timed. The example prints the mean, min, max and median latency in ms, then the
detections of the last run, and logs the image and boxes to Rerun. Set `RERUN=off` to skip the viewer.

## CUDA

`--device cuda` needs the GPU build of onnxruntime (`onnxruntime-linux-x64-gpu-1.23.2.tgz`), the CUDA 12
runtime, cuBLAS, cuFFT, cuRAND and cuDNN 9 libraries on `LD_LIBRARY_PATH`, and an NVIDIA driver that supports CUDA 12.
If the CUDA execution provider cannot be registered, the example exits with an error instead of running on the CPU.

```bash
export ORT_DYLIB_PATH=/path/to/onnxruntime-linux-x64-gpu-1.23.2/lib/libonnxruntime.so
cargo run -p onnx -- --image-path img.jpg --model-path rtdetr.onnx --ort-dylib-path $ORT_DYLIB_PATH \
  --device cuda --warmup 1 --num-iterations 50
```

Sample run with `kornia.models.detection.rtdetr_r18vd_640x640.onnx` on a 640x640 image, 1 warm-up and 50 timed runs
(onnxruntime 1.23.2, Intel Core 5 210H, RTX 4050 Laptop GPU with driver 550, CUDA 12.4 runtime, cuDNN 9.1):

| Device | Mean (ms) | Min (ms) | Max (ms) | Median (ms) |
|---|---|---|---|---|
| cpu | 187.2 | 164.4 | 389.9 | 180.8 |
| cuda | 15.6 | 14.6 | 17.9 | 15.2 |
