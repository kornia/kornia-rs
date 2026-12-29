//! Both builds of the nearest kernels against the CPU path. The public functions
//! are covered in `warp::nearest_tests`.

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::cuda::tests_warp::{
    check_affine_u8, check_perspective_u8, for_each_affine_case, for_each_perspective_case, Build,
};
use crate::interpolation::InterpolationMode;

fn check<const C: usize>(
    build: Build,
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 6],
) {
    let mode = InterpolationMode::Nearest;
    check_affine_u8::<C>(src_size, dst_size, m, mode, |stream, src, dst, m_inv| {
        let map = InverseMap::Affine(m_inv);
        launch_build::<C>(build, stream, src, dst, map, src_size, dst_size);
    });
}

fn launch_build<const C: usize>(
    build: Build,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    map: InverseMap,
    src_size: (usize, usize),
    dst_size: (usize, usize),
) {
    let oxide = || build.select(stream, oxide_kernel(stream, map, C as u32));
    let dims = |(w, h): (usize, usize)| (w as u32, h as u32);
    let (src_size, dst_size) = (dims(src_size), dims(dst_size));
    launch(stream, src, dst, map, src_size, dst_size, C as u32, oxide).unwrap();
}

/// The shared cases (a half-pixel shift makes every coordinate a tie, a right
/// angle has tiny steps that the CPU judges on the row constant) and steps around
/// the threshold for that.
fn check_bit_exact<const C: usize>(build: Build) {
    for_each_affine_case(|src, dst, m| check::<C>(build, src, dst, m));
    // Steps on both sides of the 1e-6 at which the CPU changes its bounds test.
    for step in [4e-8, 9e-7, -9e-7, 2e-6, -2e-6] {
        let transpose = [0.0, 1.0, 0.0, 1.0, step, 0.0];
        let shear = [1.0, 0.0, 0.0, step, 1.0, 0.0];
        check::<C>(build, (40, 30), (50, 45), &transpose);
        check::<C>(build, (40, 30), (50, 45), &shear);
    }
}

#[test]
fn warp_affine_u8_nearest_c1_bit_exact() {
    check_bit_exact::<1>(Build::Oxide);
}

#[test]
fn warp_affine_u8_nearest_c3_bit_exact() {
    check_bit_exact::<3>(Build::Oxide);
}

#[test]
fn warp_affine_u8_nearest_c4_bit_exact() {
    check_bit_exact::<4>(Build::Oxide);
}

#[test]
fn warp_affine_u8_nearest_c1_nvrtc_fallback_bit_exact() {
    check_bit_exact::<1>(Build::Nvrtc);
}

#[test]
fn warp_affine_u8_nearest_c3_nvrtc_fallback_bit_exact() {
    check_bit_exact::<3>(Build::Nvrtc);
}

#[test]
fn warp_affine_u8_nearest_c4_nvrtc_fallback_bit_exact() {
    check_bit_exact::<4>(Build::Nvrtc);
}

fn check_perspective_bit_exact<const C: usize>(build: Build) {
    let mode = InterpolationMode::Nearest;
    for_each_perspective_case(|src_size, dst_size, m| {
        check_perspective_u8::<C>(src_size, dst_size, m, mode, |stream, src, dst, m_inv| {
            let map = InverseMap::Perspective(m_inv);
            launch_build::<C>(build, stream, src, dst, map, src_size, dst_size);
        });
    });
}

#[test]
fn warp_perspective_u8_nearest_c1_bit_exact() {
    check_perspective_bit_exact::<1>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_nearest_c3_bit_exact() {
    check_perspective_bit_exact::<3>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_nearest_c4_bit_exact() {
    check_perspective_bit_exact::<4>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_nearest_c1_nvrtc_fallback_bit_exact() {
    check_perspective_bit_exact::<1>(Build::Nvrtc);
}

#[test]
fn warp_perspective_u8_nearest_c3_nvrtc_fallback_bit_exact() {
    check_perspective_bit_exact::<3>(Build::Nvrtc);
}

#[test]
fn warp_perspective_u8_nearest_c4_nvrtc_fallback_bit_exact() {
    check_perspective_bit_exact::<4>(Build::Nvrtc);
}

/// Empty images and short buffers are errors, found before a kernel is loaded.
#[test]
fn warp_u8_nearest_bad_sizes() {
    let stream = default_stream();
    let affine = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let perspective = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let src = stream.alloc_zeros::<u8>(48).unwrap();
    let mut dst = stream.alloc_zeros::<u8>(48).unwrap();
    let ok = (4, 4);
    for (src_size, dst_size) in [
        ((0, 4), ok),
        (ok, (4, 0)),
        ((5, 4), ok),
        (ok, (4, 5)),
        ((u32::MAX, 4), ok),
    ] {
        for map in [
            InverseMap::Affine(&affine),
            InverseMap::Perspective(&perspective),
        ] {
            let result =
                launch_warp_u8_nearest_cuda(&stream, &src, &mut dst, map, src_size, dst_size, 3);
            assert!(
                matches!(result, Err(ImageError::Cuda(_))),
                "{src_size:?} -> {dst_size:?}: {result:?}"
            );
            let oxide = || panic!("loaded for {src_size:?} -> {dst_size:?}");
            let result = launch(&stream, &src, &mut dst, map, src_size, dst_size, 3, oxide);
            assert!(result.is_err());
        }
    }
}
