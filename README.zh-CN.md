# kornia-rs：基于 Rust 的高性能计算机视觉库

[English](README.md) | 简体中文

![Crates.io Version](https://img.shields.io/crates/v/kornia)
[![PyPI version](https://badge.fury.io/py/kornia-rs.svg)](https://badge.fury.io/py/kornia-rs)
[![Documentation](https://img.shields.io/badge/docs.rs-kornia-orange)](https://docs.rs/kornia)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Discord](https://img.shields.io/badge/Discord-5865F2?logo=discord&logoColor=white)](https://discord.gg/HfnywwpBnD)

`kornia` crate 是一个用 [Rust](https://www.rust-lang.org/) 🦀 编写的底层计算机视觉库。

使用该库可以在你的机器学习和数据科学项目中，以[线程安全](#-python)和高效的方式进行图像 I/O、可视化及其他底层操作。

## 快速开始

`cargo run --bin hello_world -- --image-path path/to/image.jpg`

```rust
use kornia::image::Image;
use kornia::io::functional as F;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 读取图片
    let image: Image<u8, 3> = F::read_image_any_rgb8("tests/data/dog.jpeg")?;

    println!("Hello, world! 🦀");
    println!("Loaded Image size: {:?}", image.size());
    println!("\nGoodbyte!");

    Ok(())
}
```

```bash
Hello, world! 🦀
Loaded Image size: ImageSize { width: 258, height: 195 }

Goodbyte!
```

## 功能特性

- 🦀库主要用 [Rust](https://www.rust-lang.org/) 编写。
- 🚀 多线程高效的图像 I/O、图像处理和高级计算机视觉算子。
- 🔢 高效的张量和图像 API，适用于深度学习和科学计算。
- 🐍 Python 绑定通过 [PyO3/Maturin](https://github.com/PyO3/maturin) 创建。
- 📦 支持 Linux [amd64/arm64]、Macos 和 Windows。
- 支持的 Python 版本有 3.9 到 3.14，包括 free-threaded (3.14t) 构建。

### 支持的图像格式

- 支持读取 AVIF、BMP、DDS、Farbeld、GIF、HDR、ICO、JPEG (libjpeg-turbo)、OpenEXR、PNG、PNM、TGA、TIFF、WebP 格式的图片。

### 图像处理

- 支持图像灰度化、缩放、裁剪、旋转、翻转、填充、归一化、反归一化等多种图像处理操作。

### 视频处理

- 支持摄像头视频帧捕获和视频写入。

## 🛠️ 安装

### >_ 系统依赖

根据你需要的功能，可能需要在系统中安装以下依赖：

#### v4l（Video4Linux 摄像头支持）

```bash
sudo apt-get install clang
```

#### turbojpeg

```bash
sudo apt-get install nasm
```

#### gstreamer

```bash
sudo apt-get install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
```

** 查看 gstreamer 安装指南：<https://docs.rs/gstreamer/latest/gstreamer/#installation>

### 🦀 Rust

在你的 `Cargo.toml` 中添加如下内容：

```toml
[dependencies]
kornia = "0.1"
```

或者，你也可以单独使用各个子 crate：

```toml
[dependencies]
kornia-tensor = "0.1"
kornia-tensor-ops = "0.1"
kornia-io = "0.1"
kornia-image = "0.1"
kornia-imgproc = "0.1"
kornia-3d = "0.1"
kornia-apriltag = "0.1"
kornia-vlm = "0.1"
kornia-bow = "0.1"
kornia-algebra = "0.1"
```

### 🐍 Python

```bash
pip install kornia-rs
```

仅暴露了 Rust API 的子集。详见 [kornia 文档](https://kornia.readthedocs.io/en/stable/)，了解 `kornia-rs` Python 模块中暴露的函数和对象。

您可以从多个线程同时调用 `kornia-rs` 的函数，在 free-threaded Python 构建下也可以。运行时会改变自身状态的对象（例如 TSDF 体和数据增强对象）需要每个线程各用一个。大多数函数直接读取 NumPy 数组和 `Image` 的像素，并在运行期间释放 GIL。在调用返回之前，其他线程不得写入其输入（对于 `Image`，也不得通过 `img.data`、`memoryview(img)` 或 DLPack 写入），不得调整输入数组的大小，也不得使用 `out=` 数组。

## 示例：图像处理

以下示例展示如何读取一张图片，将其转为灰度图并缩放。处理后的图片会被记录到 [`rerun`](https://github.com/rerun-io/rerun) 流中。

更多用例请查阅 [`examples`](https://github.com/kornia/kornia-rs/tree/main/examples) 目录。

```rust
use kornia::{image::{Image, ImageSize}, imgproc};
use kornia::io::functional as F;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 读取图片
    let image: Image<u8, 3> = F::read_image_any_rgb8("tests/data/dog.jpeg")?;
    let image_viz = image.clone();

    let image_f32: Image<f32, 3> = image.cast_and_scale::<f32>(1.0 / 255.0)?;

    // 转为灰度图
    let mut gray = Image::<f32, 1>::from_size_val(image_f32.size(), 0.0)?;
    imgproc::color::gray_from_rgb(&image_f32, &mut gray)?;

    // 缩放图片
    let new_size = ImageSize {
        width: 128,
        height: 128,
    };

    let mut gray_resized = Image::<f32, 1>::from_size_val(new_size, 0.0)?;
    imgproc::resize::resize_native(
        &gray, &mut gray_resized,
        imgproc::interpolation::InterpolationMode::Bilinear,
    )?;

    println!("gray_resize: {:?}", gray_resized.size());

    // 创建 Rerun 记录流
    let rec = rerun::RecordingStreamBuilder::new("Kornia App").spawn()?;

    rec.log(
        "image",
        &rerun::Image::from_elements(
            image_viz.as_slice(),
            image_viz.size().into(),
            rerun::ColorModel::RGB,
        ),
    )?;

    rec.log(
        "gray",
        &rerun::Image::from_elements(gray.as_slice(), gray.size().into(), rerun::ColorModel::L),
    )?;

    rec.log(
        "gray_resize",
        &rerun::Image::from_elements(
            gray_resized.as_slice(),
            gray_resized.size().into(),
            rerun::ColorModel::L,
        ),
    )?;

    Ok(())
}
```

![Screenshot from 2024-03-09 14-31-41](https://github.com/kornia/kornia-rs/assets/5157099/afdc11e6-eb36-4fcc-a6a1-e2240318958d)

## Python 用法

加载图片，并直接转换为 numpy 数组，方便与其他库集成。

```python
import kornia_rs as K
import numpy as np
import torch

# 使用 libjpeg-turbo 加载图片
img: np.ndarray = K.read_image_jpeg("dog.jpeg")

# 或者，加载其他格式
# img: np.ndarray = K.read_image_any("dog.png")

assert img.shape == (195, 258, 3)

# 转为 dlpack 以导入 torch
img_t = torch.from_dlpack(img)
assert img_t.shape == (195, 258, 3)
```

将图片写入磁盘

```python
import kornia_rs as K
import numpy as np

# 使用 libjpeg-turbo 加载图片
img: np.ndarray = K.read_image_jpeg("dog.jpeg")

# 写入图片到磁盘
K.write_image_jpeg("dog_copy.jpeg", img)
```

使用 `turbojpeg` 后端对图像流进行编码或解码

```python
import kornia_rs as K

# 用 kornia-rs 加载图片
img = K.read_image_jpeg("dog.jpeg")

# 用 jpeg 编码图片
image_encoder = K.ImageEncoder()
image_encoder.set_quality(95)  # 设置编码质量

# 获取编码后的流
img_encoded: list[int] = image_encoder.encode(img)

# 解码回图片
image_decoder = K.ImageDecoder()

decoded_img: np.ndarray = image_decoder.decode(bytes(img_encoded))
```

使用 `kornia-rs` 后端和 SIMD 加速缩放图片

```python
import kornia_rs as K

# 用 kornia-rs 加载图片
img = K.read_image_jpeg("dog.jpeg")

# 缩放图片
resized_img = K.resize(img, (128, 128), interpolation="bilinear")

assert resized_img.shape == (128, 128, 3)
```

## 🧑‍💻 开发

前置条件：系统中需安装 `rust` 和 `python3`。

安装 rustup
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

安装 [`pixi`](https://pixi.sh) 用于包管理和环境管理
```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

克隆仓库到本地目录
```bash
git clone https://github.com/kornia/kornia-rs.git
```

安装依赖
```bash
pixi install
```

可用命令：

```bash
pixi run rust-check        # 检查 Rust 编译（所有目标）
pixi run rust-clippy       # 运行 clippy（所有目标，警告视为错误）
pixi run rust-fmt          # 格式化 Rust 代码
pixi run rust-lint         # 运行所有 Rust lint（fmt + clippy + check）
pixi run rust-test         # 运行 Rust 测试
pixi run rust-test-release # 运行 Rust 测试（release 模式）
pixi run rust-clean        # 清理 Rust 构建产物
pixi run py-build          # 构建 kornia-py（开发模式）
pixi run py-build-release  # 构建 kornia-py（release 模式）
pixi run py-test           # 运行 pytest
pixi run cpp-build         # 构建 C++ 库（debug）
pixi run cpp-test          # 构建并运行 C++ 测试
```
### 🐳 Devcontainer

本项目包含开发容器，提供一致的开发环境。

开发容器已配置好所有构建和测试 `kornia-rs` 所需的依赖和工具，确保不同机器和环境下开发体验一致。

**使用方法**

1. **安装 Remote - Containers 扩展**：在 Visual Studio Code 中，从扩展视图（`Ctrl+Shift+X`）安装 `Remote - Containers` 扩展。

2. **在容器中打开项目**：
    - 在 Visual Studio Code 中打开 `kornia-rs` 项目文件夹。
    - 按 `F1` 并选择 `Remote-Containers: Reopen in Container`。

Visual Studio Code 会构建容器并在其中打开项目。你可以在容器环境中开发、构建和测试项目。

### 🦀 Rust

编译项目并运行测试

```bash
pixi run rust-test
```

如需运行指定包的测试：

```bash
pixi run rust-test-package <package-name>
```

运行 clippy 检查：

```bash
pixi run rust-clippy
```

### 🐍 Python

构建 Python wheel 包，需使用 `maturin` 包。使用如下命令构建 wheel：

```bash
pixi run py-build
```

运行测试：

```bash
pixi run py-test
```

## 💜 贡献

本项目为 [Kornia](https://github.com/kornia/kornia) 的子项目。欢迎加入社区与我们交流，或通过 <https://opencollective.com/kornia> 赞助项目。

### AI 政策

欢迎使用 AI 工具。[AI_POLICY.md](AI_POLICY.md) 是 Kornia 组织统一的 AI 政策：每个贡献都由一位人类提交者负责并能解释；在 PR 模板和提交 trailer 中披露 AI 的使用；`good first issue` 不得使用 AI；bug 报告需要由人复现的最小复现示例。每个 PR 的技术要求（测试日志、关联 issue、库引用、复用现有工具、使用 `Result<T, E>` 处理错误）见 [CONTRIBUTING.md](CONTRIBUTING.md#policies-and-guidelines)。AI 审查仅供参考，由人类维护者批准。

## 论文引用

如果您在研究中使用了 kornia-rs，请引用：

```bibtex
@misc{2505.12425,
Author = {Edgar Riba and Jian Shi and Aditya Kumar and Andrew Shen and Gary Bradski},
Title = {Kornia-rs: A Low-Level 3D Computer Vision Library In Rust},
Year = {2025},
Eprint = {arXiv:2505.12425},
}
```
