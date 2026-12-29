//! Every op that returns a `Result` rejects an image that the CPU cannot use.
//! Add one row to each table for a new op, and one row for each extra operand.

use crate::{
    canny::canny,
    clahe::clahe,
    color::*,
    connected_components::{connected_components, Connectivity},
    contours::{find_contours, ContourApproximationMode, ContoursError, RetrievalMode},
    core::{bitwise_and, hconcat},
    crop::crop_image,
    depth::{flying_pixel_mask, invalidate_masked_depth},
    distance_transform::{distance_transform_vanilla, DistanceTransformExecutor},
    draw::{draw_filled_polygon, draw_line, draw_polygon},
    enhance::{add_weighted, adjust_brightness},
    features::*,
    filter::*,
    flip::{horizontal_flip, vertical_flip},
    histogram::equalize_hist,
    interpolation::*,
    metrics::{huber, l1_loss, mse, psnr},
    morphology::*,
    normalize::{find_min_max, normalize_mean_std, normalize_min_max},
    optical_flow_pyr_lk::{LkFrame, LkWindowError},
    padding::{pad_to_square, spatial_padding, Padding2D, PaddingMode},
    preprocess::{PreprocessError, PreprocessorBuilder},
    pyramid::*,
    resize::{resize, resize_fast_u8, resize_opencv_f32, resize_opencv_u8},
    threshold::*,
    warp::*,
};
#[cfg(not(feature = "cuda"))]
use crate::{
    histogram::compute_histogram,
    optical_flow_pyr_lk::{LkPyramidU8, PyrLkU8Error},
};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_tensor::{MemoryDomain, Tensor};
use std::sync::Arc;

const SIZE: ImageSize = ImageSize {
    width: 8,
    height: 8,
};
const NO_PADDING: Padding2D = Padding2D {
    top: 0,
    bottom: 0,
    left: 0,
    right: 0,
};
const CONSTANT: PaddingMode = PaddingMode::Constant;
const BILINEAR: InterpolationMode = InterpolationMode::Bilinear;
const AFFINE: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
const TRIANGLE: [(i64, i64); 3] = [(0, 0), (0, 7), (7, 0)];
const PERSPECTIVE: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// Borrows zero pixels as read-only host memory or as device memory.
fn borrowed<T: Copy + Default + Send + Sync + 'static, const C: usize>(
    size: ImageSize,
    domain: MemoryDomain,
) -> Image<T, C> {
    let pixels = Arc::new(vec![T::default(); size.width * size.height * C]);
    // SAFETY: `pixels` holds all values of the image and the image keeps it alive. No
    // code writes it, and host code does not read it if it claims device memory.
    unsafe { Image::from_borrowed_readonly(size, pixels.as_ptr(), domain, pixels.clone()) }.unwrap()
}

fn host<T: Copy + Default + Send + Sync + 'static, const C: usize>(size: ImageSize) -> Image<T, C> {
    Image::from_size_val(size, T::default()).unwrap()
}

macro_rules! assert_errors {
    ($error:pat, $($op:literal => $call:expr,)+) => {$(
        let result = $call.map(|_| ());
        assert!(matches!(result, Err($error)), "{}: {result:?}", $op);
    )+};
}

#[test]
fn rejects_readonly_dst() {
    fn dst<T: Copy + Default + Send + Sync + 'static, const C: usize>() -> Image<T, C> {
        borrowed(SIZE, MemoryDomain::Host)
    }
    let (g, g3) = (&host::<u8, 1>(SIZE), &host::<u8, 3>(SIZE));
    let (f, f3) = (&host::<f32, 1>(SIZE), &host::<f32, 3>(SIZE));
    let (d1, d3) = (&host::<f64, 1>(SIZE), &host::<f64, 3>(SIZE));
    let half = ImageSize {
        width: 4,
        height: 4,
    };
    let (g_half, f_half) = (&host::<u8, 1>(half), &host::<f32, 1>(half));
    let empty = &host::<u8, 1>([0, 0].into());
    let fill = Padding2D {
        top: 8,
        left: 8,
        ..NO_PADDING
    };
    let kernel = &Kernel::new(KernelShape::Box { size: 3 });
    let table = &RemapTable::from_maps(f, f, SIZE, RemapQuantisation::Q10Trunc).unwrap();
    let (yuv422, yuv420) = (&[0u8; 128][..], &[0u8; 96][..]);

    assert_errors! { ImageError::ReadOnlyDestination,
        "crop_image" => crop_image(g, &mut dst(), 0, 0),
        "horizontal_flip" => horizontal_flip(g, &mut dst()),
        "vertical_flip" => vertical_flip(g, &mut dst()),
        "hconcat" => hconcat(vec![g], &mut dst()),
        "bitwise_and" => bitwise_and(g, g, &mut dst(), g),
        "spatial_padding" => spatial_padding(g, &mut dst(), NO_PADDING, CONSTANT, [0]),
        "spatial_padding, empty src" => spatial_padding(empty, &mut dst(), fill, CONSTANT, [0]),
        "pad_to_square" => pad_to_square(g, &mut dst(), CONSTANT, [0]),
        "draw_line" => draw_line(&mut dst(), (0, 0), (7, 7), [1], 1),
        "draw_polygon" => draw_polygon(&mut dst(), &TRIANGLE, [1], 1),
        "draw_filled_polygon" => draw_filled_polygon(&mut dst(), &TRIANGLE, [1], [1], 0),

        "linear_rgb_from_rgb" => linear_rgb_from_rgb(f3, &mut dst()),
        "rgb_from_lab f64" => rgb_from_lab(d3, &mut dst()),
        "gray_from_rgb u8" => gray_from_rgb(g3, &mut dst()),
        "gray_from_rgb f32" => gray_from_rgb(f3, &mut dst()),
        "gray_from_rgb f64" => gray_from_rgb(d3, &mut dst()),
        "rgb_from_gray u8" => rgb_from_gray(g, &mut dst()),
        "rgb_from_gray f32" => rgb_from_gray(f, &mut dst()),
        "rgb_from_gray f64" => rgb_from_gray(d1, &mut dst()),
        "hls_from_rgb" => hls_from_rgb(f3, &mut dst()),
        "hls_from_rgb f64" => hls_from_rgb(d3, &mut dst()),
        "rgb_from_hls" => rgb_from_hls(f3, &mut dst()),
        "rgb_from_hls f64" => rgb_from_hls(d3, &mut dst()),
        "hsv_from_rgb" => hsv_from_rgb(f3, &mut dst()),
        "hsv_from_rgb f64" => hsv_from_rgb(d3, &mut dst()),
        "rgb_from_hsv" => rgb_from_hsv(f3, &mut dst()),
        "rgb_from_hsv f64" => rgb_from_hsv(d3, &mut dst()),
        "rgb_from_rgba" => rgb_from_rgba(&host(SIZE), &mut dst(), None),
        "rgb_from_bgra" => rgb_from_bgra(&host(SIZE), &mut dst(), None),
        "bgr_from_rgb u8" => bgr_from_rgb(g3, &mut dst()),
        "bgr_from_rgb f32" => bgr_from_rgb(f3, &mut dst()),
        "bgr_from_rgb f64" => bgr_from_rgb(d3, &mut dst()),
        "rgba_from_rgb u8" => rgba_from_rgb(g3, &mut dst()),
        "rgba_from_rgb f32" => rgba_from_rgb(f3, &mut dst()),
        "rgba_from_rgb f64" => rgba_from_rgb(d3, &mut dst()),
        "bgra_from_rgb u8" => bgra_from_rgb(g3, &mut dst()),
        "bgra_from_rgb f32" => bgra_from_rgb(f3, &mut dst()),
        "bgra_from_rgb f64" => bgra_from_rgb(d3, &mut dst()),
        "ycbcr_from_rgb u8" => ycbcr_from_rgb(g3, &mut dst()),
        "ycbcr_from_rgb f32" => ycbcr_from_rgb(f3, &mut dst()),
        "ycbcr_from_rgb f64" => ycbcr_from_rgb(d3, &mut dst()),
        "rgb_from_yuv u8" => rgb_from_yuv(g3, &mut dst()),
        "rgb_from_yuv f32" => rgb_from_yuv(f3, &mut dst()),
        "rgb_from_yuv f64" => rgb_from_yuv(d3, &mut dst()),
        "rgb_from_yuyv" => rgb_from_yuyv(yuv422, &mut dst()),
        "rgb_from_nv12" => rgb_from_nv12(yuv420, &mut dst()),
        "convert_yuyv_to_rgb_u8" =>
            convert_yuyv_to_rgb_u8(yuv422, &mut dst(), YuvToRgbMode::Bt601Full),
        "sepia_from_rgb_u8" => sepia_from_rgb_u8(g3, &mut dst()),
        "sepia_from_rgb_f32" => sepia_from_rgb_f32(f3, &mut dst()),
        "apply_colormap" => apply_colormap(g, &mut dst(), ColormapType::Jet),
        "rgb_from_bayer" => rgb_from_bayer(g, BayerPattern::Rggb, &mut dst()),

        "box_sum_u8" => box_sum_u8(g, &mut dst(), (1, 1)),
        "box_mean_u8" => box_mean_u8(g, &mut dst(), (1, 1)),
        "box_blur" => box_blur(f, &mut dst(), (3, 3)),
        "box_blur_u8" => box_blur_u8(g, &mut dst(), (3, 3)),
        "box_blur_fast" => box_blur_fast(f, &mut dst(), (1.0, 1.0)),
        "gaussian_blur_u8" => gaussian_blur_u8(g, &mut dst(), (3, 3), (1.0, 1.0)),
        "sobel" => sobel(f, &mut dst(), 3),
        "spatial_gradient_float dx" => spatial_gradient_float(f, &mut dst(), &mut host(SIZE)),
        "spatial_gradient_float dy" => spatial_gradient_float(f, &mut host(SIZE), &mut dst()),
        "spatial_gradient_float_parallel_row dx" =>
            spatial_gradient_float_parallel_row(f, &mut dst(), &mut host(SIZE)),
        "spatial_gradient_float_parallel_row dy" =>
            spatial_gradient_float_parallel_row(f, &mut host(SIZE), &mut dst()),
        "spatial_gradient_float_parallel dx" =>
            spatial_gradient_float_parallel(f, &mut dst(), &mut host(SIZE)),
        "spatial_gradient_float_parallel dy" =>
            spatial_gradient_float_parallel(f, &mut host(SIZE), &mut dst()),
        "scharr_spatial_gradient_float dx" =>
            scharr_spatial_gradient_float(f, &mut dst(), &mut host(SIZE)),
        "scharr_spatial_gradient_float dy" =>
            scharr_spatial_gradient_float(f, &mut host(SIZE), &mut dst()),
        "scharr_spatial_gradient_separable_f32 dx" =>
            scharr_spatial_gradient_separable_f32(f, &mut dst(), &mut host(SIZE)),
        "scharr_spatial_gradient_separable_f32 dy" =>
            scharr_spatial_gradient_separable_f32(f, &mut host(SIZE), &mut dst()),
        "laplacian_u8" => laplacian_u8(g, &mut dst()),
        "integral_image_f32" => integral_image_f32(f, &mut dst()),
        "integral_image_u8" => integral_image_u8(g, &mut dst()),
        "bilateral_filter" => bilateral_filter(g, &mut dst(), 3, 1.0, 1.0),
        "bilateral_filter, copy" => bilateral_filter(g, &mut dst(), 3, 0.0, 0.0),
        "median_blur u8" => median_blur(g, &mut dst(), 3),
        "median_blur f32" => median_blur(f, &mut dst(), 3),

        "add_weighted" => add_weighted(f, 1.0, f, 1.0, 0.0, &mut dst()),
        "adjust_brightness" => adjust_brightness(f, &mut dst(), 1.0, false),
        "normalize_mean_std" => normalize_mean_std(f, &mut dst(), &[0.0], &[1.0]),
        "normalize_min_max" => normalize_min_max(f, &mut dst(), 0.0, 1.0),
        "threshold_binary" => threshold_binary(g, &mut dst(), 1, 2),
        "in_range" => in_range(g, &mut dst(), &[0], &[1]),
        "threshold_otsu" => threshold_otsu(g, &mut dst(), 255),
        "AdaptiveThresholdMean" =>
            AdaptiveThresholdMean::new(3, 0, 255).unwrap().apply(g, &mut dst()),
        "equalize_hist" => equalize_hist(g, &mut dst()),
        "clahe" => clahe(g, &mut dst(), 2.0, (2, 2)),
        "canny" => canny(g, &mut dst(), 1.0, 2.0, false),
        "connected_components" => connected_components(g, &mut dst(), Connectivity::Four),

        "pyrup_f32" => pyrup_f32(f_half, &mut dst()),
        "pyrup_u8" => pyrup_u8(g_half, &mut dst()),
        "pyrdown_f32" => pyrdown_f32(&host::<f32, 1>([16, 16].into()), &mut dst()),
        "pyrdown_separable_f32" =>
            pyrdown_separable_f32(&host([16, 16].into()), &mut dst()),
        "pyrdown_u8" => pyrdown_u8(&host::<u8, 1>([16, 16].into()), &mut dst()),
        "resize" => resize(f_half, &mut dst(), BILINEAR),
        "resize, same size" => resize(f, &mut dst(), BILINEAR),
        "resize_fast_u8" => resize_fast_u8(g_half, &mut dst(), BILINEAR),
        "resize_opencv_u8" => resize_opencv_u8(g_half, &mut dst(), BILINEAR),
        "resize_opencv_f32" => resize_opencv_f32(f_half, &mut dst(), BILINEAR),
        "warp_affine" => warp_affine(f, &mut dst(), &AFFINE, BILINEAR),
        "warp_affine_u8" => warp_affine_u8(g, &mut dst(), &AFFINE, BILINEAR),
        "warp_affine_u8, nearest" =>
            warp_affine_u8(g, &mut dst(), &AFFINE, InterpolationMode::Nearest),
        "warp_perspective" => warp_perspective(f, &mut dst(), &PERSPECTIVE, BILINEAR),
        "warp_perspective_u8" => warp_perspective_u8(g, &mut dst(), &PERSPECTIVE, BILINEAR),
        "warp_perspective_u8, nearest" =>
            warp_perspective_u8(g, &mut dst(), &PERSPECTIVE, InterpolationMode::Nearest),
        "remap" => remap(f, &mut dst(), f, f, BILINEAR),
        "remap_u8" => remap_u8(g, &mut dst(), f, f, BILINEAR),
        "remap_u8_table" => remap_u8_table(g, &mut dst(), table),

        "dilate" => dilate(g, &mut dst(), kernel, CONSTANT, [0]),
        "erode" => erode(g, &mut dst(), kernel, CONSTANT, [0]),
        "open" => open(g, &mut dst(), kernel, CONSTANT, [0]),
        "close" => close(g, &mut dst(), kernel, CONSTANT, [0]),
        "erode_label_boundaries" =>
            erode_label_boundaries(g, &mut dst(), 1, Connectivity::Four, 0),
        "flying_pixel_mask" => flying_pixel_mask(f, &mut dst(), 1.0, 1.0, 1),
        "invalidate_masked_depth" => invalidate_masked_depth(f, g, &mut dst()),
        "hessian_response" => hessian_response(f, &mut dst()),
        "dog_response" => dog_response(f, &mut dst(), 1.0, 2.0),
        "non_max_suppression" => non_max_suppression(f, &mut dst(), 0.0),
        "gftt_response" => gftt_response(f, &mut dst(), 3, 3, false),
        "HarrisResponse::compute" => HarrisResponse::new(SIZE).compute(f, &mut dst()),
        "HarrisResponse::compute_u8" => HarrisResponse::new(SIZE).compute_u8(g, &mut dst()),
    }

    // The kernels do not write an empty `dst`.
    let empty_dst = &mut borrowed::<u8, 1>([0, 0].into(), MemoryDomain::Host);
    assert!(box_mean_u8(empty, empty_dst, (1, 1)).is_ok());
    assert!(median_blur(empty, empty_dst, 3).is_ok());
    assert!(resize_fast_u8(empty, empty_dst, BILINEAR).is_ok());
}

/// With `cuda`, an op with a GPU path reports the residency of the pair instead.
#[test]
fn rejects_device_image_without_writing() {
    macro_rules! rejects {
        ($($op:literal => $call:expr,)+) => {
            assert_errors! {
                ImageError::UnsupportedDevice | ImageError::MixedResidency,
                $($op => $call,)+
            }
        };
    }
    let device = MemoryDomain::Device { id: 0 };
    let (g, g3) = (
        &borrowed::<u8, 1>(SIZE, device),
        &borrowed::<u8, 3>(SIZE, device),
    );
    let (f, f3) = (
        &borrowed::<f32, 1>(SIZE, device),
        &borrowed::<f32, 3>(SIZE, device),
    );
    let (hg, hf) = (&host::<u8, 1>(SIZE), &host::<f32, 1>(SIZE));
    let dst = &mut Image::<u8, 1>::from_size_val(SIZE, 7).unwrap();
    let dst_f = &mut Image::<f32, 1>::from_size_val(SIZE, 7.0).unwrap();
    let wide = &mut Image::<u8, 1>::from_size_val([16, 8].into(), 7).unwrap();
    let kernel = &Kernel::new(KernelShape::Box { size: 3 });
    let table = &RemapTable::from_maps(hf, hf, SIZE, RemapQuantisation::Q10Trunc).unwrap();

    rejects! {
        "crop_image" => crop_image(g, dst, 0, 0),
        "horizontal_flip" => horizontal_flip(f, dst_f),
        "vertical_flip" => vertical_flip(f, dst_f),
        "hconcat" => hconcat(vec![hg, g], wide),
        "bitwise_and src2" => bitwise_and(hg, g, dst, hg),
        "bitwise_and mask" => bitwise_and(hg, hg, dst, g),
        "spatial_padding" => spatial_padding(g, dst, NO_PADDING, CONSTANT, [0]),
        "pad_to_square" => pad_to_square(g, dst, CONSTANT, [0]),
        "draw_line" => draw_line(&mut borrowed(SIZE, device), (0, 0), (7, 7), [1], 1),
        "gray_from_rgb" => gray_from_rgb(g3, dst),
        "lab_from_rgb" => lab_from_rgb(f3, &mut host(SIZE)),
        "rgb_from_yuyv" => rgb_from_yuyv(&[0; 128], &mut borrowed(SIZE, device)),
        "yuyv_from_rgb" => yuyv_from_rgb(g3, &mut [0; 128]),
        "nv12_from_rgb" => nv12_from_rgb(g3, &mut [0; 96]),
        "apply_colormap" => apply_colormap(g, &mut host(SIZE), ColormapType::Jet),
        "gaussian_blur" => gaussian_blur(f, dst_f, (3, 3), (1.0, 1.0)),
        "scharr" => scharr(f, dst_f, 3),
        "median_blur" => median_blur(g, dst, 3),
        "spatial_gradient_float" => spatial_gradient_float(f, dst_f, &mut host(SIZE)),
        "add_weighted src2" => add_weighted(hf, 1.0, f, 1.0, 0.0, dst_f),
        "find_min_max" => find_min_max(f),
        "threshold_truncate" => threshold_truncate(g, dst, 1),
        "canny" => canny(g, dst, 1.0, 2.0, false),
        "build_pyramid" => build_pyramid(f, 1),
        "resize" => resize(f, &mut host([4, 4].into()), BILINEAR),
        "resize_opencv_u8" => resize_opencv_u8(g, dst, BILINEAR),
        "warp_perspective" => warp_perspective(f, dst_f, &PERSPECTIVE, BILINEAR),
        "remap src" => remap(f, dst_f, hf, hf, BILINEAR),
        "remap_u8_table" => remap_u8_table(g, dst, table),
        "RemapTable::from_maps x" => RemapTable::from_maps(f, hf, SIZE, RemapQuantisation::Q10Trunc),
        "RemapTable::from_maps y" => RemapTable::from_maps(hf, f, SIZE, RemapQuantisation::Q10Trunc),
        "interpolate_pixel" => interpolate_pixel(f, 0.0, 0.0, 0, BILINEAR),
        "dilate" => dilate(g, dst, kernel, CONSTANT, [0]),
        "invalidate_masked_depth mask" => invalidate_masked_depth(hf, g, dst_f),
        "non_max_suppression" => non_max_suppression(f, dst_f, 0.0),
        "mse image1" => mse(f, hf),
        "mse image2" => mse(hf, f),
        "psnr" => psnr(hf, f, 1.0),
        "l1_loss image1" => l1_loss(f, hf),
        "l1_loss image2" => l1_loss(hf, f),
        "huber image1" => huber(f, hf, 1.0),
        "huber image2" => huber(hf, f, 1.0),
        "distance_transform_vanilla" => distance_transform_vanilla(f),
        "DistanceTransformExecutor" => DistanceTransformExecutor::new().execute(f),
        "OrbDetector::detect" => OrbDetector::new().detect(f),
        "OrbDetector::extract" => OrbDetector::new().extract(f, &[], &[], &[]),
        "OrbDetector::build_pyramid_u8_into" =>
            OrbDetector::new().build_pyramid_u8_into(g, &mut Vec::new()),
        "OrbDetector::detect_and_extract_u8" => OrbDetector::new().detect_and_extract_u8(g),
        "OrbDetector::detect_and_extract_u8_into" => OrbDetector::new()
            .detect_and_extract_u8_into(g, &mut OrbScratch::default(), &mut OrbFeatures::default()),
        "OrbDetector::detect_and_extract_u8_from_pyramid" =>
            OrbDetector::new().detect_and_extract_u8_from_pyramid(&[g]),
        "OrbCvDetector" =>
            OrbCvDetector::default().detect_and_extract_u8(g, &mut OrbCvScratch::default()),
    }
    // With `cuda`, these calls give `ImageError::Cuda`. `compute_histogram` needs the
    // CUDA stream of the image. `remap` does not accept device maps for host images.
    #[cfg(not(feature = "cuda"))]
    rejects! {
        "compute_histogram" => compute_histogram(g, &mut [0; 256], 256),
        "remap map_x" => remap(hf, dst_f, f, hf, BILINEAR),
        "remap map_y" => remap(hf, dst_f, hf, f, BILINEAR),
        "remap_u8 map_x" => remap_u8(hg, dst, f, hf, BILINEAR),
        "remap_u8 map_y" => remap_u8(hg, dst, hf, f, BILINEAR),
    }
    #[cfg(not(feature = "cuda"))]
    assert_errors! { PyrLkU8Error::Image(ImageError::UnsupportedDevice),
        "LkPyramidU8" => LkPyramidU8::new(g, 3, 0, false),
    }
    assert_errors! { LkWindowError::Image(ImageError::UnsupportedDevice),
        "LkFrame::new" => LkFrame::new(g, 3, 0),
        "LkFrame::rebuild" => LkFrame::new(hg, 3, 0).unwrap().rebuild(g, 1),
    }
    assert_errors! { ContoursError::Image(ImageError::UnsupportedDevice),
        "find_contours" =>
            find_contours(g, RetrievalMode::List, ContourApproximationMode::None),
    }
    let preprocessor = PreprocessorBuilder::new().build().unwrap();
    let tensor = &mut Tensor::<f32, 4>::zeros([1, 3, 8, 8]);
    assert_errors! { PreprocessError::NotHostData,
        "Preprocessor" => preprocessor.run(g3, tensor),
    }
    let borrowed_tensor = |domain| {
        let pixels = Arc::new(vec![0.0f32; 192]);
        // SAFETY: `pixels` holds all 192 values and the tensor keeps it alive. No code
        // writes it, and host code does not read it if it claims device memory.
        unsafe {
            Tensor::from_borrowed_readonly(
                [1, 3, 8, 8],
                pixels.as_ptr(),
                192,
                domain,
                pixels.clone(),
            )
        }
        .unwrap()
    };
    let hg3 = &host::<u8, 3>(SIZE);
    assert_errors! { PreprocessError::NotHostData,
        "Preprocessor, device dst" => preprocessor.run(hg3, &mut borrowed_tensor(device)),
    }
    assert_errors! { PreprocessError::Image(ImageError::ReadOnlyDestination),
        "Preprocessor, read-only dst" => preprocessor.run(hg3, &mut borrowed_tensor(MemoryDomain::Host)),
    }

    assert!(dst.as_slice().iter().all(|&v| v == 7));
    assert!(dst_f.as_slice().iter().all(|&v| v == 7.0));
    assert!(wide.as_slice().iter().all(|&v| v == 7));
}

#[test]
fn accepts_readonly_src_unified_memory_and_unread_images() {
    let src = &borrowed::<f32, 1>(SIZE, MemoryDomain::Host);
    let dst = &mut host::<f32, 1>(SIZE);
    assert!(bitwise_and(
        &borrowed::<u8, 1>(SIZE, MemoryDomain::Host),
        &host(SIZE),
        &mut host(SIZE),
        &host(SIZE)
    )
    .is_ok());
    assert!(spatial_gradient_float(src, dst, &mut host(SIZE)).is_ok());
    let unified = &borrowed::<f32, 1>(SIZE, MemoryDomain::Unified { id: 0 });
    assert!(spatial_gradient_float(unified, dst, &mut host(SIZE)).is_ok());

    // These calls do not read the device image.
    let device = MemoryDomain::Device { id: 0 };
    let no_columns = &borrowed::<u8, 1>([0, 8].into(), device);
    let g = &host::<u8, 1>(SIZE);
    assert!(hconcat(vec![g, no_columns], &mut host::<u8, 1>(SIZE)).is_ok());
    #[cfg(not(feature = "cuda"))]
    {
        let (src, empty) = (
            &borrowed::<f32, 1>(SIZE, device),
            &host::<f32, 1>([0, 0].into()),
        );
        let dst = &mut host([0, 0].into());
        assert!(warp_perspective(src, dst, &PERSPECTIVE, BILINEAR).is_ok());
        assert!(remap(src, dst, empty, empty, BILINEAR).is_ok());
    }
}
