# Kornia: kornia-imgproc

[![Crates.io](https://img.shields.io/crates/v/kornia-imgproc.svg)](https://crates.io/crates/kornia-imgproc)
[![Documentation](https://docs.rs/kornia-imgproc/badge.svg)](https://docs.rs/kornia-imgproc)
[![License](https://img.shields.io/crates/l/kornia-imgproc.svg)](https://github.com/kornia/kornia/blob/main/LICENSE)

> **Image processing algorithms for the Kornia ecosystem.**

## 🚀 Overview

`kornia-imgproc` provides a collection of standard and advanced image processing algorithms. It is designed to work seamlessly with `kornia-image` and `kornia-tensor`, offering high-performance implementations of common computer vision tasks.

## 🔑 Key Features

*   **Geometric Transformations:** Resize, crop, flip, rotate, and warp images.
*   **Color Space Conversions:** Convert between RGB, BGR, Grayscale, HSV, YUV, and other color spaces.
*   **Filtering:** Box blur, Gaussian blur, Median filter (`u8`, `u16`, `f32`), Sobel, and custom kernels.
*   **Depth Filtering:** Flying-pixel detection and removal at depth discontinuities, ignoring missing depth (`u16` zero; `f32` zero, negative, infinite or NaN), CPU and CUDA.
*   **Morphological Operations:** Dilation, Erosion, Opening, and Closing for structure aware image transformations.
*   **Label-Boundary Erosion:** Overwrite every pixel within a radius of a differently labelled pixel in `u8` / `u16` label maps (4- or 8-connectivity), CPU and CUDA.
*   **Calibration:** Camera calibration and image undistortion.
*   **Normalization:** Min/max scaling, mean/std normalization.
*   **Histograms:** Compute and manipulate image histograms.
*   **Thresholding:** Fixed thresholds and adaptive mean binary thresholding (`threshold::AdaptiveThresholdMean`) for grayscale `u8` images, with replicated borders and an integer offset. `threshold::threshold_otsu` chooses one threshold for the whole image from its histogram; `threshold::compute_otsu_threshold` returns only the threshold, and `threshold::compute_otsu_threshold_with_separability` returns the threshold and its separability `eta`.
*   **Feature Detection:** (Experimental) Corner detection and feature extraction. `features::good_features_to_track` finds Shi-Tomasi corners in the grid cells existing tracks leave empty, and `features::corner_sub_pix` refines corners as OpenCV's `cornerSubPix`. For u8 ORB stage timings, set `KORNIA_ORB_TRACE` before the first extraction. Both detectors share this process-wide setting: any value (including `0` or empty) enables timing; leave it unset to disable it.
    With the `cuda` feature, `cuda::harris::launch_harris_f32` computes f32 Harris responses on device buffers.
*   **Box Sum and Mean:** `filter::box_sum_u8` and `filter::box_mean_u8` compute the exact `u32` sum and the exact mean, rounded half up, of the window around each pixel of a grayscale `u8` image. The odd sides of the window can differ, borders are replicated, and the running time is O(width × height) for any window size. A sum covers at most 16,843,009 pixels.
*   **Integral Image:** `filter::integral_image_u8` builds an exact `u32` summed-area table of a `u8` image (wrapping past 2^32; a box sum read with wrapping arithmetic stays exact while the box itself sums to less than 2^32), and `filter::integral_image_f32` an `f32` one. With the `cuda` feature, `cuda::filter::launch_integral_image_u8_cuda` builds the same `u32` table on the GPU.
*   **Table Remap:** `interpolation::RemapTable` precomputes a constant map's taps and weights once; `interpolation::remap_u8_table` applies it to a mono `u8` image without allocating, byte-identical to `remap_u8` or with OpenCV's `CV_16SC2` quantisation.
*   **Pyramidal LK (f32):** `optical_flow_pyr_lk::build_lk_pyramid` builds one frame's pyramid (gradients on demand, in-place `rebuild` without allocating), and `calc_optical_flow_pyr_lk_with_pyramids` tracks between two of them, bit for bit like `calc_optical_flow_pyr_lk`.
*   **Window LK:** `optical_flow_pyr_lk::{LkFrame, extract_template, track_template}` track one window at a time with the fixed-point LK, computing gradients on each template's patch only; one level equals `calc_optical_flow_pyr_lk_u8` bit for bit.
*   **Contours:** Find image contours and compute their properties.
*   **Serial builds:** the default `rayon` feature runs the kernels on the rayon pool; with `default-features = false` they run on the calling thread with the same results and rayon leaves the dependency tree.

## 📦 Installation

Add the following to your `Cargo.toml`:

```toml
[dependencies]
kornia-imgproc = "0.1.0"
```

## 🛠️ Usage

### Normalizing an Image

```rust
use kornia_image::{Image, ImageSize};
use kornia_imgproc::normalize::normalize_mean_std;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Create a dummy f32 image
    let src = Image::<f32, 3>::new(
        ImageSize { width: 100, height: 100 },
        vec![0.5f32; 100 * 100 * 3]
    )?;

    // 2. Normalize with mean and std
    let mut dst = Image::<f32, 3>::from_size_val(src.size(), 0.0)?;
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];

    normalize_mean_std(&src, &mut dst, &mean, &std)?;

    println!("Normalized image size: {:?}", dst.size());
    Ok(())
}
```

### Color Conversion

```rust
use kornia_image::{Image, ImageSize};
use kornia_imgproc::color::{Rgb8, Gray8, ConvertColor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = Rgb8::new(
        ImageSize { width: 10, height: 10 },
        vec![0u8; 10 * 10 * 3]
    )?;

    // Convert RGB to Grayscale
    let mut gray = Gray8::from_size_val(rgb.size(), 0)?;
    rgb.convert(&mut gray)?;

    assert_eq!(gray.num_channels(), 1);
    Ok(())
}
```

## 🧩 Modules

*   **`calibration`**: Lens distortion correction.
*   **`color`**: Color space conversions.
*   **`contours`**: Contour finding and properties.
*   **`core`**: Basic image operations.
*   **`crop`**: Image cropping.
*   **`draw`**: Drawing utilities for images.
*   **`enhance`**: Image enhancement.
*   **`features`**: Feature detection.
*   **`filter`**: Convolutions and blurring.
*   **`flip`**: Image flipping operations.
*   **`histogram`**: Histogram computation.
*   **`hough`**: Straight line detection with the Hough transform.
*   **`interpolation`**: Interpolation utilities.
*   **`metrics`**: Image processing metrics.
*   **`morphology`**: Morphological operations.
*   **`normalize`**: Image normalization utilities.
*   **`padding`**: Image padding.
*   **`parallel`**: Parallelization utilities.
*   **`pyramid`**: Pyramid operations.
*   **`resize`**: Image resizing with various interpolation methods.
*   **`threshold`**: Image thresholding operations.
*   **`warp`**: Affine and perspective transformations.

## 💡 Related Examples

You can find comprehensive examples in the `examples` folder of the repository:

*   [`imgproc`](../../examples/imgproc): General image processing operations.
*   [`rotate`](../../examples/rotate): Image rotation and warping.
*   [`color_spaces`](../../examples/color_spaces): Color space conversion.
*   [`filters`](../../examples/filters): Image filtering (e.g., Sobel, Gaussian).
*   [`morphology`](../../examples/morphology/): Morphological operations (e.g., Dilation, Erosion, Opening, and Closing).
*   [`histogram`](../../examples/histogram): Histogram computation.
*   [`normalize`](../../examples/normalize): Image normalization.
*   [`normalize_ii`](../../examples/normalize_ii): Another normalization example.
*   [`undistort_image`](../../examples/undistort_image): Lens distortion correction.
*   [`undistort_points_image`](../../examples/undistort_points_image): Point undistortion.
*   [`pnp_demo`](../../examples/pnp_demo): Uses image processing for PnP.
*   [`ros-z-nodes`](../../examples/ros-z-nodes): ROS nodes using image processing.

### ORB detection

`features::OrbDetector` is ORB-SLAM3's extractor (two FAST thresholds, octree
distribution, 7x7 sigma-2 blur before rBRIEF). `detect_and_extract_u8` spreads
the pyramid levels over rayon; `detect_and_extract_u8_into` gives the same bits
on the calling thread with a caller-owned `OrbScratch` and output, and makes no
heap allocation once both are reused across same-sized frames.

`features::OrbCvDetector` is OpenCV's ORB (`cv::ORB::create` with its
defaults): the same keypoints, angles and descriptors bit for bit
(`INTER_LINEAR_EXACT` pyramid, FAST-9 with 3x3 suppression, `retainBest`, 7x7
Harris, `fastAtan2`, OpenCV's float pre-BRIEF blur), checked against OpenCV
5.0 fixtures (`benches/opencv_orb_fixtures.py`). With an `OrbCvScratch` it is
allocation-free after the first frame. Orientations are radians.

### Binary descriptor matching

`features::match_descriptors` matches fixed-width binary descriptors with
Hamming distance, an optional distance cap, mutual nearest neighbors, and a
forward Lowe ratio filter. ORB's 32-byte descriptors use POPCNT or NEON row
kernels; other widths and CPUs use a scalar row kernel. Large mutual scans
reuse forward distances for reverse minima with worker-local scratch buffers.
The ORB and projection matchers share these row kernels.

An enabled ratio filter (`max_ratio < 1.0`) rejects ambiguous zero-distance
ties. `None`, NaN, and ratios >= 1.0 disable the generic matcher's ratio filter.
Projection matching omits queries with no eligible candidate, including when
the distance cap is `u32::MAX`.

With the `cuda` feature, `cuda::hamming::HammingMatcher` returns the same pairs in the same
order for 32-byte descriptors on the GPU.

`features::match_smnn` (Hamming) and `features::match_smnn_f32` (L2) have the
contract of `kornia.feature.match_smnn`: mutual nearest neighbors with
`nearest / second_nearest <= th` in both directions, returned with the larger of
the two ratios. One pass over the distance table serves both directions. The SIFT
and cosine matchers share the float pass.
`cuda::sift::SiftMatcher::match_smnn` returns the same bits on device for integer
SIFT descriptors, and refuses others rather than truncating them.

For real EuRoC ORB matching benchmarks, including timed Rayon pool entry, run
`cargo bench -p kornia-imgproc --bench bench_features -- descriptor_matching`.
`bench_hamming_match` also provides deterministic synthetic workloads.

## 🤝 Contributing

Contributions are welcome! This crate is part of the Kornia workspace. Please refer to the main repository for contribution guidelines.

## 📄 License

This crate is licensed under the Apache-2.0 License.
