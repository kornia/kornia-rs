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
                let sx = (mi[0] * x as f32 + sx0).round().clamp(0.0, w - 1.0) as usize;
                let sy = (mi[3] * x as f32 + sy0).round().clamp(0.0, h - 1.0) as usize;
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

/// Non-finite or huge matrix coefficients neither panic nor read out of
/// bounds: every output byte is a source value or 0. A homography that cannot
/// be inverted is reported as an error instead.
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
            warp_affine_u8(&src, &mut dst, &m, InterpolationMode::Nearest)?;
            assert!(only_source_values(&dst, &src), "affine {m:?}");
        }
        for i in 0..9 {
            let mut m = homography;
            m[i] = v;
            let mut dst = Image::<u8, 3>::from_size_val(sz(7, 6), 9)?;
            match warp_perspective_u8(&src, &mut dst, &m, InterpolationMode::Nearest) {
                Ok(()) => assert!(only_source_values(&dst, &src), "homography {m:?}"),
                Err(ImageError::CannotComputeDeterminant) => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

/// `round_to_index` equals `round().clamp(..)` for ties, values one ulp either
/// side of them, negatives, NaN, infinities and values past the edge.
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
            let expected = v.round().clamp(0.0, len as f32 - 1.0) as usize;
            assert_eq!(round_to_index(v, len), expected, "v = {v:e}, len = {len}");
        }
    }
}
