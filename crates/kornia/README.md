# Kornia

[![Crates.io](https://img.shields.io/crates/v/kornia.svg)](https://crates.io/crates/kornia)
[![Documentation](https://docs.rs/kornia/badge.svg)](https://docs.rs/kornia)
[![License](https://img.shields.io/crates/l/kornia.svg)](https://github.com/kornia/kornia/blob/main/LICENSE)

> **Low-level Computer Vision Library in Rust.**

## 🚀 Overview

`kornia` is the main entry point for the Kornia computer vision ecosystem in Rust. It aggregates specialized crates into a single, cohesive library, providing a comprehensive suite of tools for image processing, geometric transformations, IO, 3D vision and camera calibration. It is designed to be **fast**, **type-safe**, and **easy to use**.

## 🔑 Ecosystem

This crate re-exports functionality from the following specialized crates:

*   **`kornia-image`**: Strongly-typed image container and memory management.
*   **`kornia-tensor`**: N-dimensional tensor library for low-level data manipulation.
*   **`kornia-tensor-ops`**: Tensor operations.
*   **`kornia-io`**: Image and video reading/writing (JPEG, PNG, GStreamer, V4L2).
*   **`kornia-imgproc`**: Image processing algorithms (resize, color, filter, warp).
*   **`kornia-3d`**: 3D vision, point clouds, and geometry.
*   **`kornia-algebra`**: Linear algebra and Lie theory (vectors, matrices, SO3, SE3).
*   **`kornia-apriltag`**: AprilTag detection.
*   **`kornia-calib`**: Multi-camera extrinsic calibration.
*   **`kornia-bow`**: Bag of visual words.

Vision language models live in [`kornia-vlm`](https://github.com/kornia/kornia-rs/tree/main/crates/kornia-vlm), which is not part of this crate and is not published on crates.io.

## 💡 Related Examples

The `examples` directory contains a wide range of examples demonstrating how to use different parts of the library. Here are a few to get you started:

*   [`hello_world`](https://github.com/kornia/kornia-rs/tree/main/examples/hello_world): A minimal example to verify your setup.
*   [`imgproc`](https://github.com/kornia/kornia-rs/tree/main/examples/imgproc): Basic image processing operations.
*   [`video_player`](https://github.com/kornia/kornia-rs/tree/main/examples/video_player): Video playback using GStreamer.
*   [`pnp_demo`](https://github.com/kornia/kornia-rs/tree/main/examples/pnp_demo): 3D pose estimation.
*   [`apriltag`](https://github.com/kornia/kornia-rs/tree/main/examples/apriltag): AprilTag detection.

Check the `examples` folder for many more!

## 📦 Installation

Add `kornia` to your `Cargo.toml`:

```toml
[dependencies]
kornia = "0.2"
```

Version 0.2 of this crate comes with the next release. Until then, use the sub-crates from crates.io, or this repository as a git dependency:

```toml
[dependencies]
kornia = { git = "https://github.com/kornia/kornia-rs" }
```

## 🛠️ Usage

```rust
use kornia::image::{Image, ImageSize, InterpolationMode};
use kornia::io::functional as F;
use kornia::imgproc::resize::resize_fast_rgb;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Read an image
    let image = F::read_image_any_rgb8("../../tests/data/dog.jpeg")?;
    println!("Loaded image: {:?}", image.size());

    // 2. Resize it
    let new_size = ImageSize { width: 128, height: 128 };
    let mut resized = Image::from_size_val(new_size, 0)?;

    resize_fast_rgb(&image, &mut resized, InterpolationMode::Bilinear)?;

    println!("Resized image: {:?}", resized.size());

    Ok(())
}
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](https://github.com/kornia/kornia-rs/blob/main/CONTRIBUTING.md) and join the discussion on GitHub.

## 📄 License

This project is licensed under the Apache-2.0 License.
