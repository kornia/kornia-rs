//! Tests of the u8 nearest-neighbour warps and their shared sampler.

use kornia_image::{Image, ImageError, ImageSize};

use super::common::round_to_index;
use super::{
    get_rotation_matrix2d, invert_affine_transform, warp_affine, warp_affine_u8, warp_perspective,
    warp_perspective_u8,
};
use crate::interpolation::InterpolationMode;

fn sz(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

/// `v.round()` (half away from zero) without `f32::round`, the reference for
/// the nearest rule. Without SSE4.1 `f32::round` is a `roundf` libm call, and
/// the one linked for x86_64-pc-windows-gnu returns 1.0 for `0.499_999_97`
/// (#1969). In f64 the truncation and the fractional part are exact for every
/// `f32` below 2^23; at or above it, and for NaN and infinities, `v` is its own
/// rounding. Equal to `f32::round` bit for bit on every non-NaN `f32` on
/// Linux.
fn round_half_away(v: f32) -> f32 {
    if v.is_nan() || v.abs() >= 8_388_608.0 {
        return v;
    }
    let a = (v as f64).abs();
    let t = a as i64 as f64;
    let r = if a - t >= 0.5 { t + 1.0 } else { t };
    (r as f32).copysign(v)
}

/// Small seeded LCG, so the sweeps are reproducible without a dependency.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// A source whose bytes are distinct-ish and never 0, so a wrong pick, a blend
/// or a missing zero-fill all show up.
fn labelled_src<const C: usize>(w: usize, h: usize) -> Result<Image<u8, C>, ImageError> {
    Image::new(
        sz(w, h),
        (0..w * h * C).map(|i| (i * 37 % 251 + 1) as u8).collect(),
    )
}

/// Every output byte is 0 or occurs in the source: nothing was blended.
fn only_source_values<const C: usize>(dst: &Image<u8, C>, src: &Image<u8, C>) -> bool {
    dst.as_slice()
        .iter()
        .all(|v| *v == 0 || src.as_slice().contains(v))
}

fn affine_matches_f32_nearest<const C: usize>() -> Result<(), ImageError> {
    let src = labelled_src::<C>(23, 17)?;
    let src_f = src.map(|&v| v as f32)?;
    let matrices: [[f32; 6]; 7] = [
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 22.0, 0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        [0.5, 0.0, 0.25, 0.0, 0.5, 0.75],
        [1.0, 0.0, 3.4, 0.0, 1.0, -2.6],
        get_rotation_matrix2d((11.0, 8.0), 30.0, 1.3),
        // cos 90° ~ -4e-8: the near-zero per-column x step branch.
        get_rotation_matrix2d((11.0, 8.0), 90.0, 1.0),
    ];
    for m in &matrices {
        // Both outputs start non-zero, so pixels one warp leaves unwritten show.
        let mut dst = Image::<u8, C>::from_size_val(sz(31, 19), 7)?;
        let mut dst_f = Image::<f32, C>::from_size_val(sz(31, 19), 7.0)?;
        warp_affine_u8(&src, &mut dst, m, InterpolationMode::Nearest)?;
        warp_affine(&src_f, &mut dst_f, m, InterpolationMode::Nearest)?;
        let expected: Vec<u8> = dst_f.as_slice().iter().map(|&v| v as u8).collect();
        assert_eq!(dst.as_slice(), expected.as_slice(), "matrix {m:?}");
        assert!(only_source_values(&dst, &src), "matrix {m:?}");
    }
    Ok(())
}

/// On these transforms the u8 nearest warp gives the same bytes as the f32
/// `Nearest` warp, for every channel count.
#[test]
fn warp_affine_u8_nearest_matches_f32_nearest() -> Result<(), ImageError> {
    affine_matches_f32_nearest::<1>()?;
    affine_matches_f32_nearest::<3>()?;
    affine_matches_f32_nearest::<4>()
}

/// The u8 affine nearest rule written out per pixel, independent of the kernel.
fn affine_nearest_reference(src: &Image<u8, 1>, m: &[f32; 6], size: ImageSize) -> Vec<u8> {
    let mi = invert_affine_transform(m);
    let (w, h) = (src.cols() as f32, src.rows() as f32);
    let valid = |d: f32, s0: f32, x: usize, len: f32| {
        let s = if d.abs() < 1e-6 {
            s0
        } else {
            d * x as f32 + s0
        };
        (0.0..len).contains(&s)
    };
    let mut out = vec![0u8; size.width * size.height];
    for y in 0..size.height {
        let (sx0, sy0) = (mi[1] * y as f32 + mi[2], mi[4] * y as f32 + mi[5]);
        for x in 0..size.width {
            if valid(mi[0], sx0, x, w) && valid(mi[3], sy0, x, h) {
                let sx = round_half_away(mi[0] * x as f32 + sx0).clamp(0.0, w - 1.0) as usize;
                let sy = round_half_away(mi[3] * x as f32 + sy0).clamp(0.0, h - 1.0) as usize;
                out[y * size.width + x] = src.as_slice()[sy * src.cols() + sx];
            }
        }
    }
    out
}

/// The u8 affine nearest warp follows its per-pixel rule on a seeded sweep of
/// thin sources and quarter-step coefficients. The first matrix is a
/// one-column sliver where the f32 warp's analytic span rejects the whole row.
#[test]
fn warp_affine_u8_nearest_follows_per_pixel_rule() -> Result<(), ImageError> {
    let mut rng = Lcg(1723);
    let mut cases = vec![([0.75, 0.25, 3.5, -0.25, 0.75, 2.0], sz(1, 4), sz(10, 9))];
    for _ in 0..3000 {
        let m = [(); 6].map(|_| rng.below(33) as f32 * 0.25 - 4.0);
        let src = sz(1 + rng.below(6) as usize, 1 + rng.below(8) as usize);
        let dst = sz(1 + rng.below(12) as usize, 1 + rng.below(12) as usize);
        cases.push((m, src, dst));
    }
    for (m, src_size, dst_size) in &cases {
        if (m[0] * m[4] - m[1] * m[3]).abs() < 0.1 {
            continue;
        }
        let src = labelled_src::<1>(src_size.width, src_size.height)?;
        let mut dst = Image::<u8, 1>::from_size_val(*dst_size, 200)?;
        warp_affine_u8(&src, &mut dst, m, InterpolationMode::Nearest)?;
        let expected = affine_nearest_reference(&src, m, *dst_size);
        assert_eq!(
            dst.as_slice(),
            expected.as_slice(),
            "matrix {m:?}, src {src_size:?}"
        );
    }
    Ok(())
}

fn perspective_matches_f32_nearest<const C: usize>(
    matrices: &[[f32; 9]],
    src_size: ImageSize,
    dst_size: ImageSize,
) -> Result<(), ImageError> {
    let src = labelled_src::<C>(src_size.width, src_size.height)?;
    let src_f = src.map(|&v| v as f32)?;
    for m in matrices {
        let mut dst = Image::<u8, C>::from_size_val(dst_size, 7)?;
        // The f32 warp leaves pixels outside the source unwritten; the u8 one
        // sets them to 0.
        let mut dst_f = Image::<f32, C>::from_size_val(dst_size, 0.0)?;
        warp_perspective_u8(&src, &mut dst, m, InterpolationMode::Nearest)?;
        warp_perspective(&src_f, &mut dst_f, m, InterpolationMode::Nearest)?;
        let expected: Vec<u8> = dst_f.as_slice().iter().map(|&v| v as u8).collect();
        assert_eq!(dst.as_slice(), expected.as_slice(), "matrix {m:?}");
        assert!(only_source_values(&dst, &src), "matrix {m:?}");
    }
    Ok(())
}

/// The u8 perspective nearest warp gives the same bytes as the f32 `Nearest`
/// warp into a zero-filled destination, for every channel count.
#[test]
fn warp_perspective_u8_nearest_matches_f32_nearest() -> Result<(), ImageError> {
    let matrices = [
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 22.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0],
        [0.9, 0.12, 3.5, -0.08, 1.05, -2.25, 0.0012, -0.0009, 1.0],
        [1.1, -0.2, 1.0, 0.15, 0.95, 0.5, -0.004, 0.003, 1.0],
    ];
    let (src, dst) = (sz(23, 17), sz(31, 19));
    perspective_matches_f32_nearest::<1>(&matrices, src, dst)?;
    perspective_matches_f32_nearest::<3>(&matrices, src, dst)?;
    perspective_matches_f32_nearest::<4>(&matrices, src, dst)
}

/// The same parity on a seeded sweep of small sources and random homographies.
#[test]
fn warp_perspective_u8_nearest_matches_f32_nearest_sweep() -> Result<(), ImageError> {
    let mut rng = Lcg(31);
    for _ in 0..500 {
        let mut m = [(); 9].map(|_| rng.below(33) as f32 * 0.25 - 4.0);
        m[6] = rng.below(21) as f32 * 0.01 - 0.1;
        m[7] = rng.below(21) as f32 * 0.01 - 0.1;
        m[8] = 1.0;
        if super::perspective::invert_homography(&m).is_none() {
            continue;
        }
        let src = sz(1 + rng.below(8) as usize, 1 + rng.below(8) as usize);
        let dst = sz(1 + rng.below(12) as usize, 1 + rng.below(12) as usize);
        perspective_matches_f32_nearest::<1>(&[m], src, dst)?;
    }
    Ok(())
}

/// Empty images are a no-op or a zero fill, not a panic.
#[test]
fn warp_u8_nearest_empty_images() -> Result<(), ImageError> {
    let affine = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let homography = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let src = labelled_src::<3>(4, 4)?;
    let empty = Image::<u8, 3>::new(sz(0, 0), vec![])?;

    let mut dst = Image::<u8, 3>::new(sz(0, 0), vec![])?;
    warp_affine_u8(&src, &mut dst, &affine, InterpolationMode::Nearest)?;
    warp_perspective_u8(&src, &mut dst, &homography, InterpolationMode::Nearest)?;

    let mut dst = Image::<u8, 3>::from_size_val(sz(3, 2), 9)?;
    warp_affine_u8(&empty, &mut dst, &affine, InterpolationMode::Nearest)?;
    assert!(dst.as_slice().iter().all(|&v| v == 0));
    let mut dst = Image::<u8, 3>::from_size_val(sz(3, 2), 9)?;
    warp_perspective_u8(&empty, &mut dst, &homography, InterpolationMode::Nearest)?;
    assert!(dst.as_slice().iter().all(|&v| v == 0));
    Ok(())
}

#[test]
fn warp_perspective_u8_nearest_rejects_singular_matrix() -> Result<(), ImageError> {
    let src = labelled_src::<1>(4, 4)?;
    let mut dst = Image::<u8, 1>::from_size_val(sz(4, 4), 0)?;
    let singular = [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0];
    assert!(matches!(
        warp_perspective_u8(&src, &mut dst, &singular, InterpolationMode::Nearest),
        Err(ImageError::CannotComputeDeterminant)
    ));
    Ok(())
}

/// The u8 warps have nearest and bilinear kernels only; other modes are an
/// error and leave `dst` untouched.
#[test]
fn warp_u8_rejects_unsupported_interpolation() -> Result<(), ImageError> {
    let affine = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let homography = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let src = labelled_src::<1>(4, 4)?;
    let mut dst = Image::<u8, 1>::from_size_val(sz(4, 4), 9)?;
    for mode in [InterpolationMode::Bicubic, InterpolationMode::Lanczos] {
        assert!(matches!(
            warp_affine_u8(&src, &mut dst, &affine, mode),
            Err(ImageError::UnsupportedInterpolation(m)) if m == mode
        ));
        assert!(matches!(
            warp_perspective_u8(&src, &mut dst, &homography, mode),
            Err(ImageError::UnsupportedInterpolation(m)) if m == mode
        ));
    }
    assert!(dst.as_slice().iter().all(|&v| v == 9));
    Ok(())
}

/// One result of `warp_u8_nearest_non_finite_matrices`: `v` is the special
/// coefficient, and `dst` was filled with 9.
fn check_special(
    result: Result<(), ImageError>,
    dst: &Image<u8, 3>,
    src: &Image<u8, 3>,
    v: f32,
    what: &str,
) {
    match result {
        Ok(()) => {
            assert!(v.is_finite(), "{what} was accepted");
            assert!(only_source_values(dst, src), "{what}");
        }
        Err(ImageError::CannotComputeDeterminant) => {
            assert!(dst.as_slice().iter().all(|&b| b == 9), "{what}");
        }
        Err(e) => panic!("{what}: {e}"),
    }
}

/// Non-finite or huge matrix coefficients neither panic nor read out of
/// bounds: every output byte is a source value or 0, or the call is an error
/// and `dst` is unchanged. NaN and infinity are always errors.
#[test]
fn warp_u8_nearest_non_finite_matrices() -> Result<(), ImageError> {
    let src = labelled_src::<3>(5, 4)?;
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e30,
        -1e30,
        f32::MAX,
    ];
    let affine = [0.9, 0.2, 1.5, -0.1, 1.1, -0.5];
    let homography = [0.9, 0.2, 1.5, -0.1, 1.1, -0.5, 0.01, -0.02, 1.0];
    for v in specials {
        for i in 0..6 {
            let mut m = affine;
            m[i] = v;
            let mut dst = Image::<u8, 3>::from_size_val(sz(7, 6), 9)?;
            let result = warp_affine_u8(&src, &mut dst, &m, InterpolationMode::Nearest);
            check_special(result, &dst, &src, v, &format!("affine {m:?}"));
            // A large translation is valid and moves the image out of view.
            if v.abs() == 1e30 && (i == 2 || i == 5) {
                assert!(dst.as_slice().iter().all(|&b| b == 0), "affine {m:?}");
            }
        }
        for i in 0..9 {
            let mut m = homography;
            m[i] = v;
            let mut dst = Image::<u8, 3>::from_size_val(sz(7, 6), 9)?;
            let result = warp_perspective_u8(&src, &mut dst, &m, InterpolationMode::Nearest);
            check_special(result, &dst, &src, v, &format!("homography {m:?}"));
        }
    }
    Ok(())
}

/// `round_to_index` equals `round().clamp(..)` ([`round_half_away`]) for
/// ties, values one ulp either side of them, negatives, NaN, infinities and
/// values past the edge.
#[test]
fn round_to_index_matches_round_and_clamp() {
    for len in [1usize, 2, 37] {
        let mut values = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            -f32::MAX,
            -1.5,
            -0.5,
            -1e-7,
            -0.0,
            0.499_999_97,
            1e9,
            16_777_217.0,
        ];
        for i in 0..=(len + 2) * 64 {
            let v = i as f32 / 64.0 - 1.0;
            values.extend([v, v.next_up(), v.next_down()]);
        }
        for v in values {
            let expected = round_half_away(v).clamp(0.0, len as f32 - 1.0) as usize;
            assert_eq!(round_to_index(v, len), expected, "v = {v:e}, len = {len}");
        }
    }
}

/// The CUDA kernels against the CPU path, through the public functions.
#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::Arc;

    use cudarc::driver::CudaStream;

    use super::*;
    use crate::cuda::color::test_utils::{default_stream, separate_context};
    use crate::warp::{affine::inverse_affine_matrix, perspective::invert_homography};

    /// Device vs host for one u8 nearest warp. Both destinations start at 7, so
    /// a pixel the kernel leaves unwritten shows.
    fn assert_u8_nearest_device_equals_host<const C: usize>(
        src_size: ImageSize,
        dst_size: ImageSize,
        stream: &Arc<CudaStream>,
        what: &str,
        warp: impl Fn(&Image<u8, C>, &mut Image<u8, C>) -> Result<(), ImageError>,
    ) {
        let src = labelled_src::<C>(src_size.width, src_size.height).unwrap();
        let mut cpu_dst = Image::<u8, C>::from_size_val(dst_size, 7).unwrap();
        let mut d_dst = cpu_dst.to_cuda(stream).unwrap();
        warp(&src, &mut cpu_dst).unwrap();
        warp(&src.to_cuda(stream).unwrap(), &mut d_dst).unwrap();
        assert!(
            d_dst.to_host_owned().unwrap().as_slice() == cpu_dst.as_slice(),
            "{what} C={C} {src_size:?} -> {dst_size:?}: device differs from host"
        );
    }

    /// One affine and one projective nearest warp of the same size.
    fn assert_u8_nearest_pair<const C: usize>(
        h: &[f32; 9],
        src_size: ImageSize,
        dst_size: ImageSize,
        stream: &Arc<CudaStream>,
    ) {
        let a = [h[0], h[1], h[2], h[3], h[4], h[5]];
        let affine = |s: &Image<u8, C>, d: &mut Image<u8, C>| {
            warp_affine_u8(s, d, &a, InterpolationMode::Nearest)
        };
        if inverse_affine_matrix(&a).is_ok() {
            assert_u8_nearest_device_equals_host::<C>(
                src_size,
                dst_size,
                stream,
                &format!("affine {a:?}"),
                affine,
            );
        } else {
            let src = labelled_src::<C>(src_size.width, src_size.height).unwrap();
            let dst = Image::<u8, C>::from_size_val(dst_size, 7).unwrap();
            let mut d_dst = dst.to_cuda(stream).unwrap();
            assert!(matches!(
                affine(&src.to_cuda(stream).unwrap(), &mut d_dst),
                Err(ImageError::CannotComputeDeterminant)
            ));
            assert!(d_dst.to_host_owned().unwrap().as_slice() == dst.as_slice());
        }
        if invert_homography(h).is_some() {
            assert_u8_nearest_device_equals_host::<C>(
                src_size,
                dst_size,
                stream,
                &format!("perspective {h:?}"),
                |s, d| warp_perspective_u8(s, d, h, InterpolationMode::Nearest),
            );
        }
    }

    /// Two contexts on one device: a kernel compiled in one is not valid in the other.
    #[test]
    fn u8_nearest_device_equals_host_in_separate_contexts() {
        let primary = default_stream();
        let separate = separate_context();
        let h = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for stream in [&primary, &separate.default_stream(), &primary] {
            assert_u8_nearest_pair::<3>(&h, sz(5, 7), sz(9, 6), stream);
        }
    }

    /// 35 NVRTC kernels in one context (affine C = 1, 3 and 4 are cuda-oxide), three
    /// more than the cache holds, then the first ones again.
    #[test]
    fn u8_nearest_device_equals_host_past_the_cache_cap() {
        let stream = default_stream();
        let h = [0.9, 0.2, 0.5, -0.1, 1.1, -0.5, 0.01, -0.02, 1.0];
        macro_rules! check {
            ($($c:literal)*) => {
                $(assert_u8_nearest_pair::<$c>(&h, sz(5, 7), sz(9, 6), &stream);)*
            };
        }
        check!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 1 2 3 4);
    }

    /// Seeded sweep of small images. Quarter-step coefficients put many
    /// coordinates exactly on `.5` ties and image edges; thin sources and
    /// C = 2 (no arm of its own in any other kernel) are included.
    #[test]
    fn u8_nearest_device_equals_host_on_ties_and_edges() {
        let stream = default_stream();
        let mut rng = Lcg(1795);
        for i in 0..1200 {
            let mut m = [(); 9].map(|_| rng.below(33) as f32 * 0.25 - 4.0);
            m[6] = rng.below(21) as f32 * 0.01 - 0.1;
            m[7] = rng.below(21) as f32 * 0.01 - 0.1;
            m[8] = 1.0;
            let src = sz(1 + rng.below(9) as usize, 1 + rng.below(9) as usize);
            let dst = sz(1 + rng.below(40) as usize, 1 + rng.below(20) as usize);
            match i % 4 {
                0 => assert_u8_nearest_pair::<1>(&m, src, dst, &stream),
                1 => assert_u8_nearest_pair::<2>(&m, src, dst, &stream),
                2 => assert_u8_nearest_pair::<3>(&m, src, dst, &stream),
                _ => assert_u8_nearest_pair::<4>(&m, src, dst, &stream),
            }
        }
    }

    /// Larger images under rotations and mild projective terms, where a
    /// different grouping or a fused multiply-add changes some coordinates by
    /// an ulp. The right angles give a per-column step of about 4e-8, which is
    /// judged on the row constant.
    #[test]
    fn u8_nearest_device_equals_host_on_rotations() {
        let stream = default_stream();
        let mut rng = Lcg(2024);
        let (src, dst) = (sz(641, 479), sz(701, 523));
        let angles = [0.0, 90.0, 180.0, 270.0, 45.0, 30.0]
            .into_iter()
            .chain((0..18).map(|_| rng.below(36_000) as f32 * 0.01));
        for angle in angles.collect::<Vec<_>>() {
            let scale = 0.5 + rng.below(1000) as f32 * 0.0015;
            let a = get_rotation_matrix2d((320.0, 239.0), angle, scale);
            let p = [(); 2].map(|_| rng.below(2001) as f32 * 1e-6 - 1e-3);
            let h = [a[0], a[1], a[2], a[3], a[4], a[5], p[0], p[1], 1.0];
            assert_u8_nearest_pair::<1>(&h, src, dst, &stream);
            assert_u8_nearest_pair::<3>(&h, src, dst, &stream);
        }
    }

    /// Steps on both sides of the 1e-6 threshold of `axis_in_bounds`. Row or
    /// column 0 maps to coordinate 0 plus `step * x`, so a pixel is in or out
    /// depending on which side of the threshold the step falls.
    #[test]
    fn u8_nearest_device_equals_host_on_degenerate_axes() {
        let stream = default_stream();
        for step in [4e-8, 5e-7, 9e-7, 2e-6, 1e-5] {
            for step in [step, -step] {
                // Transpose with a tiny x step, then identity with a tiny y step.
                let transpose = [0.0, 1.0, 0.0, 1.0, step, 0.0, 0.0, 0.0, 1.0];
                let shear = [1.0, 0.0, 0.0, step, 1.0, 0.0, 0.0, 0.0, 1.0];
                for h in [transpose, shear] {
                    assert_u8_nearest_pair::<1>(&h, sz(40, 30), sz(50, 45), &stream);
                    assert_u8_nearest_pair::<3>(&h, sz(40, 30), sz(50, 45), &stream);
                }
            }
        }
    }

    /// The u8 warps give the same error on the device as on the host: no
    /// bicubic or Lanczos kernel, no singular homography, no host/device pair.
    #[test]
    fn u8_warp_device_errors() {
        let stream = default_stream();
        let src = labelled_src::<3>(8, 6).unwrap();
        let d_src = src.to_cuda(&stream).unwrap();
        let mut d_dst = Image::<u8, 3>::zeros_cuda(src.size(), &stream).unwrap();
        let a = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for mode in [InterpolationMode::Bicubic, InterpolationMode::Lanczos] {
            assert!(matches!(
                warp_affine_u8(&d_src, &mut d_dst, &a, mode),
                Err(ImageError::UnsupportedInterpolation(m)) if m == mode
            ));
            assert!(matches!(
                warp_perspective_u8(&d_src, &mut d_dst, &h, mode),
                Err(ImageError::UnsupportedInterpolation(m)) if m == mode
            ));
        }
        let nearest = InterpolationMode::Nearest;
        assert!(matches!(
            warp_perspective_u8(&d_src, &mut d_dst, &[0.0; 9], nearest),
            Err(ImageError::CannotComputeDeterminant)
        ));
        assert!(matches!(
            warp_affine_u8(&src, &mut d_dst, &a, nearest),
            Err(ImageError::MixedResidency)
        ));
        assert!(matches!(
            warp_perspective_u8(&src, &mut d_dst, &h, nearest),
            Err(ImageError::MixedResidency)
        ));
    }
}
