# Correctness checks and reference outputs

A reference output (an oracle) can come from a library such as OpenCV or
NVIDIA VPI, a known answer, or Kornia's CPU implementation. Check the shape
and channel order first. NumPy can silently repeat one channel across three
and hide a shape mismatch.

| Comparison | What counts as a pass |
| --- | --- |
| Byte-exact | Every output byte matches. Use for integer results when both implementations follow the same rules. |
| Bit-exact | Every bit matches. For example, `+0.0` and `-0.0` are numerically equal but differ in their sign bit. |
| Tolerance | Error stays within the stated bound over the tested region. Specify the error metric and any excluded borders. |
| Semantic | A named property holds, such as the output containing the same detected IDs at the same locations within the stated bounds. |
| Report-only | Record the difference for inspection. The difference does not decide pass or fail, for example when libraries use different kernels or sampling rules. |

For each check, record the reference and version, input shapes and types,
operation settings, comparison rule, and the command and environment used.
Mark checks with missing references as skipped, even if the script exits successfully.

## Worked example: CUDA bilinear resize vs OpenCV

[The CUDA checker](../crates/kornia-imgproc/examples/check_correctness_cuda.py)
compares Kornia's CUDA output against OpenCV `INTER_LINEAR` using a deterministic
three-channel `f32` ramp. For bilinear resize it checks both `64×48 → 32×24`
and `32×24 → 64×48`. Each passes if the largest absolute pixel error in the
whole image is at most `2e-5`. The nearest, bicubic, and Lanczos rows in the
same resize check are report-only.

On Windows with an RTX 3050 Laptop GPU, CUDA 12.8 and OpenCV 5.1.0, the
maximum errors were `5.96e-8` for downsampling and `1.19e-7` for upsampling.
Run the checker from the repository root with NumPy and OpenCV installed.

```sh
cargo build -p kornia-imgproc --features cuda --release --example dump_cuda_resize --example dump_cuda_warp_affine --example dump_cuda_morphology
python crates/kornia-imgproc/examples/check_correctness_cuda.py
```

The [VPI checker](../crates/kornia-imgproc/examples/check_correctness_vpi.py)
prints a skip message if VPI is unavailable. The
[CPU checker](../crates/kornia-imgproc/examples/check_correctness.py) compares
CPU operations against OpenCV. For existing SIMD tolerances, see
[the SIMD guide](../crates/kornia-imgproc/SIMD.md).
