# Roadmap

This roadmap sets a direction, not a commitment. It holds the goal, the lanes and how we work.
Per-item status lives on GitHub issues (labels and native "blocked by" links), not here.

**Work queues:**
[open for agents](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+label%3Aagent-ready+-is%3Ablocked+no%3Aassignee) ·
[open for contributors](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+-is%3Ablocked+no%3Aassignee) ·
[good first issue](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee) ·
[blocked](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+is%3Ablocked) ·
[in progress](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Astatus%3Ain-progress) ·
[needs data](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Astatus%3Aneeds-data) ·
[not yet sorted](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Atriage)

How to pick up and land work: [CONTRIBUTING.md](CONTRIBUTING.md#agents-and-maintainers).
Rules for AI-assisted work: [AI_POLICY.md](AI_POLICY.md).

## Goal

**The fastest and safest 3D computer vision library in the world.**

- **Fastest, measured.** Every kernel names its reference (OpenCV, PoseLib, a paper, a Rust
  crate) and is at least as fast as it on CPU, on one core and on all cores, x86_64 and
  aarch64. The PR carries criterion numbers, before and after. GPU paths match their CPU twin.
- **Safest, checked.** No `unsafe` without a `// SAFETY:` proof. No panics in library code:
  errors are `Result`s. Fuzz or property tests wherever input is untrusted (decoders, file
  and network readers, parsers). Python bindings are sound: no undefined behaviour from any
  Python call, including bad shapes, dtypes and lifetimes.
- **Correct.** Each operator states its contract against the reference: bit-exact,
  byte-exact or a stated tolerance. A test checks it.

kornia-rs is part of the [Kornia](https://github.com/kornia/kornia) ecosystem, with Python
and C++ bindings. General kernels that [kornia-slam](https://github.com/kornia/kornia-slam)
and other kornia projects need live here, once, for every kornia user.

## Lanes

Each lane links its open issues. The `crate: <name>` labels give the area inside a lane.

- **Geometry** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Ageometry)).
  `kornia-3d`, `kornia-algebra`, `kornia-calib`, `kornia-apriltag`, `kornia-bow`: poses,
  PnP and RANSAC, pose graphs, ICP, stereo, cameras, Lie groups, the optimizer, calibration.
- **Image processing** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Aimgproc)).
  `kornia-imgproc`, `kornia-image`: filters, colour, morphology, pyramids, features, optical
  flow. Parity with OpenCV and SIMD speed (NEON, AVX2).
- **I/O and bindings** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Aio-bindings)).
  `kornia-io`, `kornia-py`, `kornia-cpp`, examples: image and video formats, capture, Python
  and C++ APIs, zero-copy interop (DLPack, NumPy). Untrusted input lives here first.
- **GPU and ML** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Agpu-ml)).
  The CUDA backend, `kornia-oxide-kernels`, `kornia-vlm`, ONNX inference.
- **Infra** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Ainfra)).
  CI, benchmarks, fuzzing, release, docs and skills.
- **Upstream** ([open](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3Alane%3Aupstream)).
  Kernels and APIs asked for by kornia-slam and other kornia projects. The downstream issue
  is "blocked by" the kornia-rs issue.

## How we work

- **Issue first.** Every PR links an issue opened before the work. New roadmap work uses the
  **Roadmap item** issue form.
- **Issues hold the state.** Once sorted, an issue has one `lane:*`, one `status:*` and one `size:*` label.
  Dependencies are native GitHub "blocked by" links, also across repositories.
- **A reference and numbers.** The PR names the library or paper it follows, the contract it
  meets, and criterion numbers for performance changes.
- **Small PRs.** One concern per PR, only what the linked issue asks.
