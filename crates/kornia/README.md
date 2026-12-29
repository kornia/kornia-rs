# Kornia

[![Crates.io](https://img.shields.io/crates/v/kornia.svg)](https://crates.io/crates/kornia)
[![Documentation](https://docs.rs/kornia/badge.svg)](https://docs.rs/kornia)
[![License](https://img.shields.io/crates/l/kornia.svg)](https://github.com/kornia/kornia-rs/blob/main/LICENSE)

> **Low-level Computer Vision Library in Rust.**

## 🚀 Overview

`kornia` is the main entry point for the Kornia computer vision ecosystem in Rust. It aggregates specialized crates into a single, cohesive library, providing a comprehensive suite of tools for image processing, geometric transformations, and I/O. It is designed to be **fast**, **type-safe**, and **easy to use**.

## 🔑 Ecosystem

This crate re-exports functionality from the following specialized crates:

*   **`kornia-image`**: Strongly-typed image container and memory management.
*   **`kornia-tensor`**: N-dimensional tensor library for low-level data manipulation.
*   **`kornia-tensor-ops`**: Tensor operations.
*   **`kornia-io`**: Image and video reading/writing (JPEG, PNG, GStreamer, V4L2).
*   **`kornia-imgproc`**: Image processing algorithms (resize, color, filter, warp).
*   **`kornia-3d`**: 3D vision, point clouds, and geometry.
*   **`kornia-algebra`**: Linear algebra through `kornia::linalg`.

## 💡 Related Examples

The `examples` directory contains a wide range of examples demonstrating how to use different parts of the library. Here are a few to get you started:

*   [`hello_world`](https://github.com/kornia/kornia-rs/tree/v0.2.1/examples/hello_world): A minimal example to verify your setup.
*   [`imgproc`](https://github.com/kornia/kornia-rs/tree/v0.2.1/examples/imgproc): Basic image processing operations.
*   [`video_player`](https://github.com/kornia/kornia-rs/tree/v0.2.1/examples/video_player): Video playback using GStreamer.
*   [`pnp_demo`](https://github.com/kornia/kornia-rs/tree/v0.2.1/examples/pnp_demo): 3D pose estimation.
*   [`smol_vlm`](https://github.com/kornia/kornia-rs/tree/v0.2.1/examples/smol_vlm): Using Vision Language Models.

Check the `examples` folder for many more!

## 📦 Installation

Add `kornia` to your `Cargo.toml`. The image, I/O and image processing modules are available by default.

```toml
[dependencies]
kornia = "0.2.1"
```

## 🛠️ Usage

Resize an RGB image with bilinear interpolation.

```rust
use kornia::image::{Image, ImageSize};
use kornia::imgproc::{interpolation::InterpolationMode, resize::resize_fast_rgb};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = Image::<u8, 3>::from_size_val(ImageSize { width: 320, height: 240 }, 128)?;
    let new_size = ImageSize { width: 128, height: 96 };
    let mut resized = Image::from_size_val(new_size, 0)?;
    resize_fast_rgb(&image, &mut resized, InterpolationMode::Bilinear)?;
    assert_eq!(resized.size(), new_size);
    Ok(())
}
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](https://github.com/kornia/kornia-rs/blob/main/CONTRIBUTING.md) and join the discussion on GitHub.

## 📄 License

This project is licensed under the Apache-2.0 License.
