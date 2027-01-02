//! Both builds of the bilinear kernels against the CPU path. The public function
//! is covered in `warp::cuda`.

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::cuda::tests_warp::{check_affine_u8, for_each_affine_case, Build};
use crate::interpolation::InterpolationMode;

fn check<const C: usize>(
    build: Build,
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 6],
    block: Option<(u32, u32)>,
) {
    let mode = InterpolationMode::Bilinear;
    check_affine_u8::<C>(src_size, dst_size, m, mode, |stream, src, dst, m_inv| {
        let oxide = || build.select(stream, oxide_kernel(stream, C as u32));
        let dims = |(w, h): (usize, usize)| (w as u32, h as u32);
        let (src_size, dst_size) = (dims(src_size), dims(dst_size));
        let ctx = stream.context();
        launch(
            ctx, stream, src, dst, m_inv, src_size, dst_size, C as u32, block, oxide,
        )
        .unwrap();
    });
}

fn check_bit_exact<const C: usize>(build: Build) {
    for_each_affine_case(|src, dst, m| check::<C>(build, src, dst, m, None));
    // Coincident boundary quotients, then a right angle whose first row
    // rounds to the excluded edge for hundreds of columns.
    let downscale = [1.0 / 16_777_216.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    check::<C>(build, (1, 1), (3, 1), &downscale, None);
    let rotation = crate::warp::get_rotation_matrix2d((512.0, 512.0), 90.0, 1.0);
    check::<C>(build, (1024, 1024), (1024, 1), &rotation, None);
    // Steps on both sides of the 1e-12 below which the CPU's span ignores the column.
    for step in [4e-13, -4e-13, 2e-12, -2e-12, 1e-6, -1e-6] {
        let transpose = [0.0, 1.0, 0.0, 1.0, step, 0.0];
        let shear = [1.0, 0.0, 0.0, step, 1.0, 0.0];
        check::<C>(build, (40, 30), (50, 45), &transpose, None);
        check::<C>(build, (40, 30), (50, 45), &shear, None);
    }
    // The span of these rows disagrees with the Q16 coordinates at its ends.
    let edges = [3.1362, 1.0, 0.0, -1.0, 1.0, -1.0];
    check::<C>(build, (3, 1), (11, 1), &edges, None);
    // A tap left of the source, which drops its weight.
    let left = [0.7, 0.0, 404.6, 0.5, 1.0, 0.0];
    check::<C>(build, (40, 3), (434, 2), &left, None);
    // Blocks other than the default one of 32 x 8.
    let m = [0.8, -0.3, 11.0, 0.4, 1.1, -7.0];
    for block in [(1, 1), (7, 3), (64, 8), (128, 1)] {
        check::<C>(build, (61, 47), (150, 45), &m, Some(block));
    }
    // Small images under seeded random matrices, most with an edge of the source in view.
    let mut state = 0x2052u32;
    let mut random = |lo: f32, hi: f32| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        lo + (hi - lo) * ((state >> 8) as f32 / (1 << 24) as f32)
    };
    for _ in 0..300 {
        let mut size = || (random(1.0, 48.0) as usize, random(1.0, 24.0) as usize);
        let (src, dst) = (size(), size());
        let mut m = [0.0; 6];
        for (i, v) in m.iter_mut().enumerate() {
            *v = if i % 3 == 2 {
                random(-20.0, 20.0)
            } else {
                random(-2.0, 2.0)
            };
        }
        check::<C>(build, src, dst, &m, None);
    }
}

#[test]
fn warp_affine_u8_bilinear_c1_bit_exact() {
    check_bit_exact::<1>(Build::Oxide);
}

#[test]
fn warp_affine_u8_bilinear_c3_bit_exact() {
    check_bit_exact::<3>(Build::Oxide);
}

#[test]
fn warp_affine_u8_bilinear_c4_bit_exact() {
    check_bit_exact::<4>(Build::Oxide);
}

#[test]
fn warp_affine_u8_bilinear_c1_nvrtc_fallback_bit_exact() {
    check_bit_exact::<1>(Build::Nvrtc);
}

#[test]
fn warp_affine_u8_bilinear_c3_nvrtc_fallback_bit_exact() {
    check_bit_exact::<3>(Build::Nvrtc);
}

#[test]
fn warp_affine_u8_bilinear_c4_nvrtc_fallback_bit_exact() {
    check_bit_exact::<4>(Build::Nvrtc);
}

/// Empty images, short buffers and blocks with more rows than the kernel has room
/// for are errors, found before a kernel is loaded.
#[test]
fn warp_affine_u8_bilinear_bad_sizes() {
    let stream = default_stream();
    let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let src = stream.alloc_zeros::<u8>(48).unwrap();
    let mut dst = stream.alloc_zeros::<u8>(48).unwrap();
    let ok = (4, 4);
    for (src_size, dst_size, block) in [
        ((0, 4), ok, None),
        (ok, (4, 0), None),
        ((5, 4), ok, None),
        (ok, (4, 5), None),
        ((u32::MAX, 4), ok, None),
        (ok, ok, Some((32, 9))),
        (ok, ok, Some((0, 8))),
    ] {
        let ((sw, sh), (dw, dh)) = (src_size, dst_size);
        let ctx = stream.context();
        let result = launch_warp_affine_u8_bilinear_cuda(
            ctx, &stream, &src, &mut dst, &m, sw, sh, dw, dh, 3, block,
        );
        assert!(
            result.is_err(),
            "{src_size:?} -> {dst_size:?}, block {block:?}"
        );
        let oxide = || panic!("loaded for {src_size:?} -> {dst_size:?}, block {block:?}");
        let result = launch(
            ctx, &stream, &src, &mut dst, &m, src_size, dst_size, 3, block, oxide,
        );
        assert!(result.is_err());
    }
    // Refused for the side, before the length of the buffer.
    let ctx = stream.context();
    let result = launch_warp_affine_u8_bilinear_cuda(
        ctx,
        &stream,
        &src,
        &mut dst,
        &m,
        1 << 31,
        1,
        4,
        4,
        3,
        None,
    );
    assert!(matches!(result, Err(CudaWarpU8Error::Cuda(_))));
}
