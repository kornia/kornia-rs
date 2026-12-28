//! Both builds of the affine nearest kernels against the CPU path. The public
//! functions are covered in `warp::nearest_tests`.

use kornia_image::{Image, ImageSize};

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::interpolation::InterpolationMode;
use crate::warp::{get_rotation_matrix2d, invert_affine_transform, warp_affine_u8};

const SENTINEL: u8 = 0xA5;

/// Which build of a kernel to test.
#[derive(Clone, Copy)]
enum Build {
    Oxide,
    Nvrtc,
}

/// Warp by the forward matrix `m` and compare with the CPU path; no byte after
/// the image may change.
fn check<const C: usize>(
    build: Build,
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 6],
) {
    let stream = default_stream();
    let size = |(width, height)| ImageSize { width, height };
    // Never 0, the value outside the source.
    let data = (0..src_size.0 * src_size.1 * C)
        .map(|i| (i * 37 % 251 + 1) as u8)
        .collect();
    let src = Image::<u8, C>::new(size(src_size), data).unwrap();
    let mut cpu = Image::<u8, C>::from_size_val(size(dst_size), 7).unwrap();
    warp_affine_u8(&src, &mut cpu, m, InterpolationMode::Nearest).unwrap();

    let m_inv = invert_affine_transform(m);
    let map = InverseMap::Affine(&m_inv);
    let oxide = match build {
        Build::Oxide => {
            let kernel = oxide_kernel(&stream, map, C as u32);
            // Without real PTX, or on an older GPU, the launcher runs NVRTC.
            let sm = stream.context().compute_capability().unwrap();
            assert_eq!(kernel.is_some(), !oxide::IS_STUB && sm >= oxide::MIN_SM);
            kernel
        }
        Build::Nvrtc => None,
    };
    let n = cpu.as_slice().len();
    let d_src = stream.clone_htod(src.as_slice()).unwrap();
    let mut d_dst = stream.clone_htod(&vec![SENTINEL; n + 64]).unwrap();
    let dims = |(w, h): (usize, usize)| (w as u32, h as u32);
    launch(
        &stream,
        &d_src,
        &mut d_dst,
        map,
        dims(src_size),
        dims(dst_size),
        C as u32,
        oxide,
    )
    .unwrap();

    let out = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let what = format!("{src_size:?} -> {dst_size:?}, C={C}, {m:?}");
    // Not `assert_eq!`, which would print whole images.
    assert!(&out[..n] == cpu.as_slice(), "GPU != CPU: {what}");
    assert!(
        out[n..].iter().all(|&b| b == SENTINEL),
        "wrote past dst: {what}"
    );
}

/// Odd sizes, one row, one column, one pixel and HD, each with an identity, a
/// half-pixel shift (every coordinate a tie), a mirror, right angles, whose tiny
/// steps the CPU judges on the row constant, a rotation with a scale, and a
/// shift that leaves most of the image outside the source.
fn check_bit_exact<const C: usize>(build: Build) {
    let sizes = [
        ((1, 1), (1, 1)),
        ((1, 67), (5, 71)),
        ((67, 1), (71, 5)),
        ((33, 21), (1, 40)),
        ((33, 21), (40, 1)),
        ((129, 97), (131, 95)),
        ((1920, 1080), (1920, 1080)),
    ];
    for (src, dst) in sizes {
        let (w, h) = (src.0 as f32, src.1 as f32);
        let center = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
        let matrices = [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.5, 0.0, 1.0, 0.5],
            [-1.0, 0.0, w - 1.0, 0.0, 1.0, 0.0],
            get_rotation_matrix2d(center, 90.0, 1.0),
            get_rotation_matrix2d(center, 180.0, 1.0),
            get_rotation_matrix2d(center, 270.0, 1.0),
            get_rotation_matrix2d(center, 37.0, 1.3),
            [1.0, 0.0, w * 0.75, 0.0, 1.0, h * -0.6],
        ];
        for m in &matrices {
            check::<C>(build, src, dst, m);
        }
    }
    // Steps on both sides of the 1e-6 at which the CPU changes its bounds test.
    for step in [4e-8, 9e-7, -9e-7, 2e-6, -2e-6] {
        let transpose = [0.0, 1.0, 0.0, 1.0, step, 0.0];
        let shear = [1.0, 0.0, 0.0, step, 1.0, 0.0];
        check::<C>(build, (40, 30), (50, 45), &transpose);
        check::<C>(build, (40, 30), (50, 45), &shear);
    }
    // Columns on both sides of 2^23, where the fractional coordinates end, and of
    // 2^24, where the odd ones do.
    for column in [1 << 23, 1 << 24] {
        let shift = [1.0, 0.0, 20.5 - column as f32, 0.0, 1.0, 0.0];
        check::<C>(build, (column + 9, 1), (64, 1), &shift);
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

/// Empty images and short buffers are errors, not launches.
#[test]
fn warp_affine_u8_nearest_bad_sizes() {
    let stream = default_stream();
    let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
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
        let map = InverseMap::Affine(&m);
        let result =
            launch_warp_u8_nearest_cuda(&stream, &src, &mut dst, map, src_size, dst_size, 3);
        assert!(
            matches!(result, Err(ImageError::Cuda(_))),
            "{src_size:?} -> {dst_size:?}: {result:?}"
        );
    }
}
