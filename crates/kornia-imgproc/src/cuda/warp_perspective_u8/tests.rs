//! Both builds of the bilinear kernels against the CPU path. The public function
//! is covered in `warp::cuda`.

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::cuda::tests_warp::{check_perspective_u8, for_each_perspective_case, Build};
use crate::interpolation::InterpolationMode;
use crate::warp::{invert_homography, warp_perspective_u8};
use kornia_image::Image;

fn check<const C: usize>(
    build: Build,
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 9],
    block: Option<(u32, u32)>,
) {
    let mode = InterpolationMode::Bilinear;
    check_perspective_u8::<C>(src_size, dst_size, m, mode, |stream, src, dst, m_inv| {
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

/// Inverse matrix that leaves 0, 1 or 2 columns of a 4 x 4 source in a row, the more
/// the lower the row: `sx = 4 (x - 2.5) / w` with `w = (y + 1) / 4`.
const NARROW: [f32; 9] = [4.0, 0.0, -10.0, 0.0, 0.25, 0.5, 0.0, 0.25, 0.25];

/// Mirror with a zoom. Column 6 maps to 0, but the CPU's quotient for the first row's
/// span rounds to a little less than 6, which leaves the column out.
const LEFT_OUT: [f32; 9] = [-0.7, 0.0, 6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// Factors that keep the map of [`LEFT_OUT`] and divide its divisor: to 1, and to the
/// two sides of the 1e-6 up to which a row has no span.
const SCALES: [f32; 3] = [1.0, (1 << 19) as f32, (1 << 20) as f32];

fn check_bit_exact<const C: usize>(build: Build) {
    for_each_perspective_case(|src, dst, m| check::<C>(build, src, dst, m, None));
    // Each matrix also negated, for a divisor below 0.
    for sign in [1.0, -1.0] {
        let check = |src, dst, m: [f32; 9]| check::<C>(build, src, dst, &m.map(|v| sign * v), None);
        check((4, 4), (9, 9), invert_homography(&NARROW).unwrap());
        for scale in SCALES {
            check((16, 8), (24, 8), LEFT_OUT.map(|v| scale * v));
        }
        // A row that enters the source at column 8 and one that leaves it there, with a
        // slope of 2^-43.
        for side in [1.0, -1.0] {
            let (slope, shift) = (-side / (1u64 << 43) as f32, side / (1u64 << 40) as f32);
            check(
                (40, 30),
                (50, 45),
                [1.0, 0.0, 0.0, slope, 1.0, shift, 0.0, 0.0, 1.0],
            );
        }
        // A slope so small that the bound of a row is above `i64::MAX`.
        for (i, slope) in [(3, 1e-19), (6, 1e-20), (6, -1e-20)] {
            let mut m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            m[i] = slope;
            check((16, 12), (20, 14), m);
        }
        // Coordinates that are not numbers: infinity times 0.
        check(
            (16, 12),
            (20, 14),
            [1e-38, 3e19, 0.0, 0.0, 1e19, 0.0, 1e-39, 0.0, 1e-19],
        );
        // The bounds overflow to a quotient that is not a number, falling then rising.
        for (tilt, w) in [(-1.0, 1e-37), (0.05, 5e-39)] {
            check(
                (40, 30),
                (10, 5),
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, tilt, 0.0, w],
            );
        }
    }
    // Blocks other than the default one of 32 x 8.
    let m = [0.8, -0.3, 11.0, 0.4, 1.1, -7.0, 1e-3, -2e-3, 1.0];
    for block in [(1, 1), (7, 3), (64, 8), (128, 1)] {
        check::<C>(build, (61, 47), (150, 45), &m, Some(block));
    }
    // Small images under seeded random matrices. The divisor often changes its sign.
    let mut state = 0x2111u32;
    let mut random = |lo: f32, hi: f32| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        lo + (hi - lo) * ((state >> 8) as f32 / (1 << 24) as f32)
    };
    for i in 0..400 {
        let mut size = || (random(1.0, 48.0) as usize, random(1.0, 24.0) as usize);
        let (src, dst) = (size(), size());
        let tilt = if i % 2 == 0 { 0.01 } else { 0.1 };
        let limits = [2.0, 2.0, 20.0, 2.0, 2.0, 20.0, tilt, tilt];
        let mut m = [1.0; 9];
        for (v, limit) in m.iter_mut().zip(limits) {
            *v = random(-limit, limit);
        }
        check::<C>(build, src, dst, &m, None);
    }
}

#[test]
fn warp_perspective_u8_bilinear_c1_bit_exact() {
    check_bit_exact::<1>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_bilinear_c3_bit_exact() {
    check_bit_exact::<3>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_bilinear_c4_bit_exact() {
    check_bit_exact::<4>(Build::Oxide);
}

#[test]
fn warp_perspective_u8_bilinear_c1_nvrtc_fallback_bit_exact() {
    check_bit_exact::<1>(Build::Nvrtc);
}

#[test]
fn warp_perspective_u8_bilinear_c3_nvrtc_fallback_bit_exact() {
    check_bit_exact::<3>(Build::Nvrtc);
}

#[test]
fn warp_perspective_u8_bilinear_c4_nvrtc_fallback_bit_exact() {
    check_bit_exact::<4>(Build::Nvrtc);
}

/// [`NARROW`] does give rows of 0, 1 and 2 sampled columns, and only a row with a span
/// leaves out column 6 of [`LEFT_OUT`].
#[test]
fn bilinear_cases_reach_narrow_and_short_spans() {
    let warp = |src_size: [usize; 2], dst_size: [usize; 2], m| {
        let src = Image::<u8, 1>::from_size_val(src_size.into(), 9).unwrap();
        let mut dst = Image::<u8, 1>::from_size_val(dst_size.into(), 7).unwrap();
        warp_perspective_u8(&src, &mut dst, &m, InterpolationMode::Bilinear).unwrap();
        dst.as_slice().to_vec()
    };
    let m = invert_homography(&NARROW).unwrap();
    assert_eq!(invert_homography(&m).unwrap(), NARROW);
    let sampled = warp([4, 4], [9, 9], m);
    let sampled = sampled
        .chunks(9)
        .map(|row| row.iter().filter(|&&v| v == 9).count());
    assert!(sampled.eq([0, 0, 1, 1, 1, 1, 2, 2, 2]));

    let column_6 = SCALES.map(|scale| warp([16, 8], [24, 8], LEFT_OUT.map(|v| scale * v))[6]);
    assert_eq!(column_6, [0, 0, 9]);
}

/// Empty images, short buffers and blocks with more rows than the kernel has room
/// for are errors, found before a kernel is loaded.
#[test]
fn warp_perspective_u8_bilinear_bad_sizes() {
    let stream = default_stream();
    let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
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
        let result = launch_warp_perspective_u8_bilinear_cuda(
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
    for (sw, sh) in [(1 << 31, 1), (1, 1 << 31)] {
        let result = launch_warp_perspective_u8_bilinear_cuda(
            stream.context(),
            &stream,
            &src,
            &mut dst,
            &m,
            sw,
            sh,
            4,
            4,
            3,
            None,
        );
        assert!(matches!(result, Err(CudaWarpU8Error::Cuda(_))));
    }
}
