// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

// Special/internal
pub(crate) mod backing;
pub(crate) mod numpy_view;
// Feature modules (alphabetical)
mod algebra;
mod apriltag;
mod arrow;
mod augmentations;
mod ba;
mod ba_affine;
mod blur;
mod bow;
mod brightness;
mod camera;
mod canny;
mod ccl;
mod color;
mod color_space;
mod contours;
mod correlative;
mod cpu;
mod crop;
mod cuda_ext;
mod depth;
#[cfg(feature = "cuda")]
mod device;
mod dispatch;
mod distance_transform;
mod dlpack;
mod enhance;
mod feature_match;
mod flip;
mod histogram;
mod homography;
mod hough;
mod icp;
mod image;
mod io;
mod lidar;
mod lidar_odometry;
mod morphology;
mod normalize;
mod orb;
mod pgo;
mod pipeline;
mod pnp;
mod pointcloud;
mod pyramid;
mod pyutils;
mod resize;
mod sampling;
mod segmentation;
mod sift;
mod stereo_matcher;
mod tsdf;
mod twoview;
mod warp;

use crate::icp::{PyICPConvergenceCriteria, PyICPResult};
use crate::image::{PyImageLayout, PyImageSize, PyPixelFormat};
#[cfg(feature = "turbojpeg")]
use crate::io::jpegturbo::{PyImageDecoder, PyImageEncoder};
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyDeprecationWarning;
use pyo3::prelude::*;

pub fn get_version() -> String {
    let version = env!("CARGO_PKG_VERSION").to_string();
    // cargo uses "1.0-alpha1" etc. while python uses "1.0.0a1", this is not full compatibility,
    // but it's good enough for now
    // see https://docs.rs/semver/1.0.9/semver/struct.Version.html#method.parse for rust spec
    // see https://peps.python.org/pep-0440/ for python spec
    // it seems the dot after "alpha/beta" e.g. "-alpha.1" is not necessary, hence why this works
    version.replace("-alpha", "a").replace("-beta", "b")
}

/// Helper to emit a deprecation warning in Python
fn warn_deprecation(py: Python<'_>, message: &str) -> PyResult<()> {
    use std::ffi::CString;
    let message_cstr = CString::new(message).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Deprecation warning message contained a null byte",
        )
    })?;

    pyo3::PyErr::warn(
        py,
        &py.get_type::<PyDeprecationWarning>(),
        message_cstr.as_c_str(),
        2,
    )
}

// Root Level Deprecated Wrappers

/// The deprecated root-level color shims always pass a numpy array, so the
/// now-polymorphic `imgproc.*` op returns numpy — recover the concrete
/// `PyImage` for the shim's declared return type.
fn as_pyimage(py: Python<'_>, obj: pyo3::Py<pyo3::PyAny>) -> PyResult<image::PyImage> {
    obj.bind(py).extract::<image::PyImage>().map_err(Into::into)
}

// Color
#[pyfunction(name = "rgb_from_gray")]
pub fn rgb_from_gray_deprecated(py: Python<'_>, image: image::PyImage) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.rgb_from_gray is deprecated. Use kornia_rs.imgproc.rgb_from_gray.",
    )?;
    as_pyimage(py, color::rgb_from_gray(py, image.bind(py).as_any())?)
}

#[pyfunction(name = "rgb_from_rgba")]
#[pyo3(signature = (image, background=None))]
pub fn rgb_from_rgba_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    background: Option<[u8; 3]>,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.rgb_from_rgba is deprecated. Use kornia_rs.imgproc.rgb_from_rgba.",
    )?;
    as_pyimage(
        py,
        color::rgb_from_rgba(py, image.bind(py).as_any(), background)?,
    )
}

#[pyfunction(name = "rgb_from_bgra")]
#[pyo3(signature = (image, background=None))]
pub fn rgb_from_bgra_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    background: Option<[u8; 3]>,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.rgb_from_bgra is deprecated. Use kornia_rs.imgproc.rgb_from_bgra.",
    )?;
    as_pyimage(
        py,
        color::rgb_from_bgra(py, image.bind(py).as_any(), background)?,
    )
}

#[pyfunction(name = "bgr_from_rgb")]
pub fn bgr_from_rgb_deprecated(py: Python<'_>, image: image::PyImage) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.bgr_from_rgb is deprecated. Use kornia_rs.imgproc.bgr_from_rgb.",
    )?;
    as_pyimage(py, color::bgr_from_rgb(py, image.bind(py).as_any())?)
}

#[pyfunction(name = "gray_from_rgb")]
pub fn gray_from_rgb_deprecated(py: Python<'_>, image: image::PyImage) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.gray_from_rgb is deprecated. Use kornia_rs.imgproc.gray_from_rgb.",
    )?;
    as_pyimage(py, color::gray_from_rgb(py, image.bind(py).as_any())?)
}

// Enhance / Histogram
#[pyfunction(name = "add_weighted")]
pub fn add_weighted_deprecated(
    py: Python<'_>,
    src1: image::PyImage,
    alpha: f32,
    src2: image::PyImage,
    beta: f32,
    gamma: f32,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.add_weighted is deprecated. Use kornia_rs.imgproc.add_weighted.",
    )?;
    enhance::add_weighted(py, src1, alpha, src2, beta, gamma)
}

#[pyfunction(name = "compute_histogram")]
pub fn compute_histogram_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    nbins: usize,
) -> PyResult<Vec<usize>> {
    warn_deprecation(
        py,
        "kornia_rs.compute_histogram is deprecated. Use kornia_rs.imgproc.compute_histogram.",
    )?;
    histogram::compute_histogram(py, image.bind(py).as_any(), nbins)
}

// ICP
#[pyfunction(name = "icp_vanilla")]
pub fn icp_vanilla_deprecated(
    py: Python<'_>,
    source: pointcloud::PyPointCloud,
    target: pointcloud::PyPointCloud,
    initial_rot: Py<PyArray2<f64>>,
    initial_trans: Py<PyArray1<f64>>,
    criteria: PyICPConvergenceCriteria,
) -> PyResult<PyICPResult> {
    warn_deprecation(
        py,
        "kornia_rs.icp_vanilla is deprecated. Use kornia_rs.k3d.icp_vanilla.",
    )?;

    icp::icp_vanilla(py, source, target, initial_rot, initial_trans, criteria)
}

// IO
#[pyfunction(name = "read_image")]
pub fn read_image_deprecated(py: Python<'_>, file_path: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    warn_deprecation(
        py,
        "kornia_rs.read_image is deprecated. Use kornia_rs.io.read_image.",
    )?;
    io::functional::read_image(py, file_path)
}

// JPEG
#[pyfunction(name = "read_image_jpeg")]
pub fn read_image_jpeg_deprecated(
    py: Python<'_>,
    file_path: &str,
    mode: &str,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.read_image_jpeg is deprecated. Use kornia_rs.io.read_image_jpeg.",
    )?;
    io::jpeg::read_image_jpeg(py, file_path, mode)
}

#[pyfunction(name = "write_image_jpeg")]
pub fn write_image_jpeg_deprecated(
    py: Python<'_>,
    file_path: &str,
    image: image::PyImage,
    mode: &str,
    quality: u8,
) -> PyResult<()> {
    warn_deprecation(
        py,
        "kornia_rs.write_image_jpeg is deprecated. Use kornia_rs.io.write_image_jpeg.",
    )?;
    io::jpeg::write_image_jpeg(py, file_path, image, mode, quality)
}

// PNG
#[pyfunction(name = "read_image_png_u8")]
pub fn read_image_png_u8_deprecated(
    py: Python<'_>,
    file_path: &str,
    mode: &str,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.read_image_png_u8 is deprecated. Use kornia_rs.io.read_image_png_u8.",
    )?;
    io::png::read_image_png_u8(py, file_path, mode)
}

#[pyfunction(name = "write_image_png_u8")]
pub fn write_image_png_u8_deprecated(
    py: Python<'_>,
    file_path: &str,
    image: image::PyImage,
    mode: &str,
) -> PyResult<()> {
    warn_deprecation(
        py,
        "kornia_rs.write_image_png_u8 is deprecated. Use kornia_rs.io.write_image_png_u8.",
    )?;
    io::png::write_image_png_u8(py, file_path, image, mode)
}

// Resize
#[pyfunction(name = "resize")]
pub fn resize_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    new_size: (usize, usize),
    interpolation: &str,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.resize is deprecated. Use kornia_rs.imgproc.resize.",
    )?;
    as_pyimage(
        py,
        resize::resize(
            py,
            image.bind(py).as_any(),
            new_size,
            interpolation,
            true,
            None,
        )?,
    )
}

// Warp
#[pyfunction(name = "warp_affine")]
pub fn warp_affine_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    m: [f32; 6],
    new_size: (usize, usize),
    interpolation: &str,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.warp_affine is deprecated. Use kornia_rs.imgproc.warp_affine.",
    )?;
    as_pyimage(
        py,
        warp::warp_affine(
            py,
            image.bind(py).as_any(),
            m,
            new_size,
            interpolation,
            None,
        )?,
    )
}

#[pyfunction(name = "warp_perspective")]
pub fn warp_perspective_deprecated(
    py: Python<'_>,
    image: image::PyImage,
    m: [f32; 9],
    new_size: (usize, usize),
    interpolation: &str,
) -> PyResult<image::PyImage> {
    warn_deprecation(
        py,
        "kornia_rs.warp_perspective is deprecated. Use kornia_rs.imgproc.warp_perspective.",
    )?;
    as_pyimage(
        py,
        warp::warp_perspective(
            py,
            image.bind(py).as_any(),
            m,
            new_size,
            interpolation,
            None,
        )?,
    )
}

// Main Python Module Definition

/// Register the device-agnostic ImageNet normalization presets on `module`.
pub(crate) fn add_imagenet_consts(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let [m0, m1, m2] = kornia_imgproc::preprocess::IMAGENET_MEAN;
    let [s0, s1, s2] = kornia_imgproc::preprocess::IMAGENET_STD;
    module.add("IMAGENET_MEAN", (m0, m1, m2))?;
    module.add("IMAGENET_STD", (s0, s1, s2))?;
    Ok(())
}

#[pymodule(gil_used = false)]
pub fn kornia_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", get_version())?;

    let algebra_mod = PyModule::new(py, "kornia_rs.algebra")?;
    algebra_mod.add_class::<algebra::PyVec3F32>()?;
    algebra_mod.add_class::<algebra::PyVec3F64>()?;
    algebra_mod.add_class::<algebra::PyMat3F32>()?;
    algebra_mod.add_class::<algebra::PyMat3F64>()?;
    algebra_mod.add_class::<algebra::PyQuatF32>()?;
    algebra_mod.add_class::<algebra::PyQuatF64>()?;
    algebra_mod.add_class::<algebra::PySO3F64>()?;
    algebra_mod.add_class::<algebra::PySE3F64>()?;
    algebra_mod.add_class::<algebra::PySim3F32>()?;
    m.add_submodule(&algebra_mod)?;

    // Deprecated root-level functions
    m.add_function(wrap_pyfunction!(rgb_from_gray_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(rgb_from_rgba_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(rgb_from_bgra_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(bgr_from_rgb_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(gray_from_rgb_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(add_weighted_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(compute_histogram_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(icp_vanilla_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(read_image_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(
        io::functional::read_image_any_deprecated,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(read_image_jpeg_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(write_image_jpeg_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(read_image_png_u8_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(write_image_png_u8_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(resize_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine_deprecated, m)?)?;
    m.add_function(wrap_pyfunction!(warp_perspective_deprecated, m)?)?;

    // Deprecated root-level classes
    // PyO3 does not support emitting a deprecation warning when a class is imported.
    // These top-level classes are retained for backward compatibility purposes only.
    // Users should import them from `kornia_rs::k3d`
    m.add_class::<PyICPConvergenceCriteria>()?;
    m.add_class::<PyICPResult>()?;

    // Image submodule
    let image_mod = PyModule::new(py, "kornia_rs.image")?;
    image_mod.add_class::<PyImageSize>()?;
    image_mod.add_class::<PyPixelFormat>()?;
    image_mod.add_class::<PyImageLayout>()?;
    image_mod.add_class::<image::PyImageApi>()?;
    image_mod.add_class::<crate::color_space::PyColorSpace>()?;
    m.add_submodule(&image_mod)?;

    // ---------------------------------------------------------------------------
    // IO submodule (Python-only)
    //
    // The helpers registered below (`kornia_rs.io.read_image`, `decode_image_*`,
    // `write_image_*`) are Python-only convenience APIs. They are intentionally
    // NOT part of the Rust public API of `kornia-io`. Rust consumers should use
    // the typed per-format functions in `kornia_io::{jpeg, png, tiff}` directly,
    // or `kornia_io::functional::read_image_any_rgb8` for a single generic RGB8
    // path. See https://github.com/kornia/kornia-rs/issues/637.
    // ---------------------------------------------------------------------------
    let io_mod = PyModule::new(py, "kornia_rs.io")?;

    // NOTE:
    // Some IO helpers (e.g. decode/enc helpers and TIFF internals)
    // are now available only under `kornia_rs.io`.
    // There are no deprecated root-scoped aliases among these functions.
    io_mod.add_function(wrap_pyfunction!(io::functional::read_image, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::decode_image_png_u8, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::decode_image_png_u16, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::read_image_png_u8, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::read_image_png_u16, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::write_image_png_u8, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::png::write_image_png_u16, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::jpeg::decode_image_jpeg, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::jpeg::read_image_jpeg, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::jpeg::write_image_jpeg, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::jpeg::encode_image_jpeg, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::read_image_tiff_f32, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::read_image_tiff_u8, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::read_image_tiff_u16, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::write_image_tiff_f32, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::write_image_tiff_u8, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::tiff::write_image_tiff_u16, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::rvl::encode_image_rvl, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::rvl::decode_image_rvl, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::rvl::write_image_rvl, &io_mod)?)?;
    io_mod.add_function(wrap_pyfunction!(io::rvl::read_image_rvl, &io_mod)?)?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_function(wrap_pyfunction!(
        io::jpegturbo::decode_image_jpegturbo,
        &io_mod
    )?)?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_function(wrap_pyfunction!(
        io::jpegturbo::encode_image_jpegturbo,
        &io_mod
    )?)?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_function(wrap_pyfunction!(
        io::jpegturbo::read_image_jpegturbo,
        &io_mod
    )?)?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_function(wrap_pyfunction!(
        io::jpegturbo::write_image_jpegturbo,
        &io_mod
    )?)?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_class::<PyImageDecoder>()?;
    #[cfg(feature = "turbojpeg")]
    io_mod.add_class::<PyImageEncoder>()?;
    #[cfg(feature = "gstreamer")]
    io_mod.add_class::<io::video::PyVideoReader>()?;
    #[cfg(feature = "gstreamer")]
    io_mod.add_class::<io::video::PyImageFormat>()?;
    #[cfg(feature = "gstreamer")]
    io_mod.add_class::<io::video::PyStreamerState>()?;
    m.add_submodule(&io_mod)?;

    // Imgproc submodule
    let imgproc_mod = PyModule::new(py, "kornia_rs.imgproc")?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_gray, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgba_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_rgba, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_bgra, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::bgr_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::gray_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::gray_from_rgb_f32, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::apply_colormap, &imgproc_mod)?)?;
    // f32 perceptual / cylindrical color conversions (3→3)
    imgproc_mod.add_function(wrap_pyfunction!(color::hsv_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_hsv, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::hls_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_hls, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::xyz_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_xyz, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::lab_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_lab, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::luv_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_luv, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::linear_rgb_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_linear_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::ycbcr_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_ycbcr, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::yuv_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_yuv, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::sepia_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_bayer, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_yuyv, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_uyvy, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_yvyu, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_nv12, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_nv21, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_i420, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::rgb_from_yv12, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::yuyv_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(color::nv12_from_rgb, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(enhance::add_weighted, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(
        histogram::compute_histogram,
        &imgproc_mod
    )?)?;
    imgproc_mod.add_function(wrap_pyfunction!(histogram::equalize_hist, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(histogram::clahe, &imgproc_mod)?)?;
    imgproc_mod.add_class::<sift::Sift>()?;
    imgproc_mod.add_class::<sift::PyKeypoint>()?;
    imgproc_mod.add_function(wrap_pyfunction!(canny::canny, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(contours::find_contours, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(
        distance_transform::distance_transform,
        &imgproc_mod
    )?)?;
    imgproc_mod.add_function(wrap_pyfunction!(hough::hough_lines, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(
        ccl::connected_components_op,
        &imgproc_mod
    )?)?;
    imgproc_mod.add_function(wrap_pyfunction!(resize::resize, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(warp::warp_affine, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(warp::warp_perspective, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(flip::horizontal_flip, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(flip::vertical_flip, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(crop::crop, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(blur::gaussian_blur, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(blur::box_blur, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(blur::median_blur, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(blur::bilateral_filter, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(blur::sobel, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(pyramid::pyrdown, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(pyramid::pyrup, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(pyramid::build_pyramid, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(morphology::dilate, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(morphology::erode, &imgproc_mod)?)?;
    imgproc_mod.add_function(wrap_pyfunction!(
        brightness::adjust_brightness_py,
        &imgproc_mod
    )?)?;
    imgproc_mod.add_function(wrap_pyfunction!(
        normalize::normalize_mean_std,
        &imgproc_mod
    )?)?;
    m.add_submodule(&imgproc_mod)?;

    // Features submodule — feature detectors and descriptors.
    let features_mod = PyModule::new(py, "kornia_rs.features")?;
    features_mod.add_class::<orb::PyOrbFeatures>()?;
    features_mod.add_function(wrap_pyfunction!(
        orb::orb_detect_and_compute,
        &features_mod
    )?)?;
    features_mod.add_function(wrap_pyfunction!(orb::fast_detect, &features_mod)?)?;
    features_mod.add_function(wrap_pyfunction!(
        feature_match::match_descriptors_py,
        &features_mod
    )?)?;
    features_mod.add_function(wrap_pyfunction!(
        feature_match::match_smnn_py,
        &features_mod
    )?)?;
    m.add_submodule(&features_mod)?;

    let bow_mod = PyModule::new(py, "kornia_rs.bow")?;
    bow_mod.add_class::<bow::OrbVocabulary>()?;
    bow_mod.add_class::<bow::BoW>()?;
    bow_mod.add_class::<bow::DirectIndex>()?;
    m.add_submodule(&bow_mod)?;

    // Augmentations submodule
    let aug_mod = PyModule::new(py, "kornia_rs.augmentations")?;
    aug_mod.add_class::<augmentations::PyColorJitter>()?;
    aug_mod.add_class::<augmentations::PyRandomHorizontalFlip>()?;
    aug_mod.add_class::<augmentations::PyRandomVerticalFlip>()?;
    aug_mod.add_class::<augmentations::PyRandomCrop>()?;
    aug_mod.add_class::<augmentations::PyRandomRotation>()?;
    aug_mod.add_class::<augmentations::PyCompose>()?;
    aug_mod.add_function(wrap_pyfunction!(augmentations::set_seed, &aug_mod)?)?;
    m.add_submodule(&aug_mod)?;

    // K3D submodule — 3D geometry: ICP, two-view pose, F/H/E model fits, triangulation.
    let k3d_mod = PyModule::new(py, "kornia_rs.k3d")?;
    k3d_mod.add_function(wrap_pyfunction!(icp::icp_vanilla, &k3d_mod)?)?;
    k3d_mod.add_class::<pnp::PnPSolverMethod>()?;
    k3d_mod.add_class::<camera::PyPinholeCamera>()?;
    k3d_mod.add_class::<camera::PyFisheyeCamera>()?;
    k3d_mod.add_class::<camera::PyCamera>()?;
    k3d_mod.add_class::<camera::stereo_rectifier::PyStereoRectifier>()?;
    k3d_mod.add_class::<sampling::PySampling>()?;
    k3d_mod.add_class::<sampling::PyRansacStats>()?;
    k3d_mod.add(
        "RansacFailureError",
        py.get_type::<sampling::RansacFailureError>(),
    )?;
    k3d_mod.add_class::<PyICPConvergenceCriteria>()?;
    k3d_mod.add_class::<PyICPResult>()?;
    k3d_mod.add_class::<twoview::PyTwoViewPose>()?;
    k3d_mod.add_class::<twoview::PyFundamental7ptSolver>()?;
    k3d_mod.add_class::<twoview::PyFundamental8ptSolver>()?;
    k3d_mod.add_class::<twoview::PyEssentialNister5ptSolver>()?;
    k3d_mod.add_class::<twoview::PyLmRefiner>()?;
    k3d_mod.add_class::<twoview::PyNoopRefiner>()?;
    k3d_mod.add_class::<twoview::PyTwoViewEstimator>()?;
    k3d_mod.add_function(wrap_pyfunction!(twoview::two_view_estimate_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(homography::find_homography_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(homography::find_fundamental_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(homography::find_essential_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(
        homography::find_essential_normalized_py,
        &k3d_mod
    )?)?;
    k3d_mod.add_function(wrap_pyfunction!(pnp::solve_pnp_ransac_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(
        pnp::solve_pnp_ransac_normalized_py,
        &k3d_mod
    )?)?;
    k3d_mod.add_class::<ba_affine::PyAffineBaResult>()?;
    k3d_mod.add_function(wrap_pyfunction!(ba::bundle_adjust_py, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(
        ba_affine::bundle_adjust_affine_py,
        &k3d_mod
    )?)?;
    k3d_mod.add_function(wrap_pyfunction!(pgo::pose_graph_optimize_py, &k3d_mod)?)?;
    k3d_mod.add_class::<stereo_matcher::PyStereoMatches>()?;
    k3d_mod.add_class::<stereo_matcher::PyStereoMatcher>()?;
    k3d_mod.add("LidarError", py.get_type::<lidar::LidarError>())?;
    k3d_mod.add_class::<lidar::PyScan>()?;
    k3d_mod.add_class::<lidar::PyLaserScan>()?;
    k3d_mod.add_function(wrap_pyfunction!(lidar::constant_velocity, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(lidar_odometry::first_per_voxel, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(lidar_odometry::align_to_map, &k3d_mod)?)?;
    k3d_mod.add_class::<lidar_odometry::PyVoxelPointMap>()?;
    k3d_mod.add_class::<lidar_odometry::PyMapIcpParams>()?;
    k3d_mod.add_class::<lidar_odometry::PyMapIcpResult>()?;
    k3d_mod.add_class::<lidar_odometry::PyAdaptiveThreshold>()?;
    k3d_mod.add(
        "CorrelativeError",
        py.get_type::<correlative::CorrelativeError>(),
    )?;
    k3d_mod.add_class::<correlative::PyLikelihoodGrid2d>()?;
    k3d_mod.add_class::<correlative::PyCorrelativeParams>()?;
    k3d_mod.add_class::<correlative::PyCorrelativeResult>()?;
    k3d_mod.add_function(wrap_pyfunction!(correlative::correlative_match, &k3d_mod)?)?;
    k3d_mod.add_function(wrap_pyfunction!(correlative::facing_points, &k3d_mod)?)?;
    k3d_mod.add_class::<tsdf::PyTsdfVolume>()?;
    k3d_mod.add_class::<tsdf::PyTsdfSensor>()?;
    k3d_mod.add_class::<tsdf::PySubmapTsdf>()?;
    m.add_submodule(&k3d_mod)?;

    // Apriltag submodule
    let apriltag_mod = PyModule::new(py, "kornia_rs.apriltag")?;
    apriltag_mod.add_class::<apriltag::PyDecodeTagsConfig>()?;
    apriltag_mod.add_class::<apriltag::PyFitQuadConfig>()?;
    apriltag_mod.add_class::<apriltag::PyAprilTagDecoder>()?;
    apriltag_mod.add_class::<apriltag::PyApriltagDetection>()?;
    apriltag_mod.add_class::<apriltag::PyQuad>()?;
    apriltag_mod.add_class::<apriltag::PyTagPose>()?;
    apriltag_mod.add_class::<apriltag::family::PyTagFamilyKind>()?;

    let apriltag_family_mod = PyModule::new(py, "kornia_rs.apriltag.family")?;
    apriltag_family_mod.add_class::<apriltag::family::PyTagFamily>()?;
    apriltag_family_mod.add_class::<apriltag::family::PyTagFamilyKind>()?;
    apriltag_family_mod.add_class::<apriltag::family::PyQuickDecode>()?;
    apriltag_family_mod.add_class::<apriltag::family::PySharpeningBuffer>()?;
    apriltag_mod.add_submodule(&apriltag_family_mod)?;

    m.add_submodule(&apriltag_mod)?;

    // CPU submodule — runtime SIMD feature probe. Lets installed wheels
    // self-report which SIMD paths the host actually exposes, complementing
    // the build-time `verify_simd_kernels.sh` that proves the assembly is
    // present in the binary.
    let cpu_mod = PyModule::new(py, "kornia_rs.cpu")?;
    cpu_mod.add_class::<cpu::PyCpuFeatures>()?;
    cpu_mod.add_function(wrap_pyfunction!(cpu::cpu_features, &cpu_mod)?)?;
    m.add_submodule(&cpu_mod)?;

    // Pipeline submodule — fused preprocessing kernels.
    let pipeline_mod = PyModule::new(py, "kornia_rs.pipeline")?;
    pipeline_mod.add_function(wrap_pyfunction!(
        pipeline::resize_normalize_to_tensor,
        &pipeline_mod
    )?)?;
    pipeline_mod.add_function(wrap_pyfunction!(
        pipeline::resize_normalize_to_tensor_batch,
        &pipeline_mod
    )?)?;
    pipeline_mod.add_class::<pipeline::Preprocessor>()?;
    m.add_submodule(&pipeline_mod)?;

    // Segmentation submodule — COCO RLE ↔ mask conversions.
    let seg_mod = PyModule::new(py, "kornia_rs.segmentation")?;
    seg_mod.add_function(wrap_pyfunction!(segmentation::rle_to_mask, &seg_mod)?)?;
    seg_mod.add_function(wrap_pyfunction!(segmentation::mask_to_rle, &seg_mod)?)?;
    m.add_submodule(&seg_mod)?;

    // Depth submodule — depth sampling under segmentation masks.
    let depth_mod = PyModule::new(py, "kornia_rs.depth")?;
    depth_mod.add_function(wrap_pyfunction!(depth::sample_depth, &depth_mod)?)?;
    m.add_submodule(&depth_mod)?;

    // Register submodules in sys.modules so `from kornia_rs.image import Image` works
    let modules =
        unsafe { pyo3::Bound::from_borrowed_ptr(py, pyo3::ffi::PyImport_GetModuleDict()) };
    for (name, submod) in [
        ("kornia_rs.algebra", &algebra_mod),
        ("kornia_rs.image", &image_mod),
        ("kornia_rs.io", &io_mod),
        ("kornia_rs.imgproc", &imgproc_mod),
        ("kornia_rs.k3d", &k3d_mod),
        ("kornia_rs.apriltag", &apriltag_mod),
        ("kornia_rs.apriltag.family", &apriltag_family_mod),
        ("kornia_rs.augmentations", &aug_mod),
        ("kornia_rs.pipeline", &pipeline_mod),
        ("kornia_rs.features", &features_mod),
        ("kornia_rs.bow", &bow_mod),
        ("kornia_rs.cpu", &cpu_mod),
        ("kornia_rs.segmentation", &seg_mod),
        ("kornia_rs.depth", &depth_mod),
    ] {
        modules.set_item(name, submod)?;
    }

    add_imagenet_consts(m)?;

    // Tensor/Preprocessor are not CUDA-specific — both run CPU-only without the
    // `cuda` feature — so they're registered unconditionally at the top level
    // rather than under kornia_rs.cuda. `cuda_ext::register` (the `kornia_rs.cuda`
    // submodule: Stream, is_available, mem_get_info) is likewise always present,
    // degrading gracefully (`is_available() == False`, clear errors on
    // device-only calls) on a build without `cuda`.
    m.add_class::<cuda_ext::PyTensor>()?;
    m.add_class::<cuda_ext::PyPreprocessor>()?;
    cuda_ext::register(py, m)?;

    Ok(())
}
