use super::*;
use kernels::DepthRepr;
use kornia_image::ImageSize;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn sz(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

/// Indices of the non-zero mask entries.
fn flagged(mask: &Image<u8, 1>) -> Vec<usize> {
    mask.as_slice()
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0)
        .map(|(i, _)| i)
        .collect()
}

/// Every `f32` encoding of a missing measurement.
const F32_INVALID: [f32; 6] = [0.0, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];

#[test]
fn validity_rule() {
    assert!(!is_valid_depth_u16(0));
    for d in [1u16, 1000, u16::MAX] {
        assert!(is_valid_depth_u16(d));
    }
    for d in F32_INVALID {
        assert!(!is_valid_depth_f32(d), "{d}");
    }
    for d in [f32::MIN_POSITIVE, 1e-6, 1.0, 1e6, f32::MAX] {
        assert!(is_valid_depth_f32(d), "{d}");
    }
    // The kernels' rule is the public one.
    for d in [0u16, 1, u16::MAX] {
        assert_eq!(d.is_valid(), is_valid_depth_u16(d));
    }
    for d in F32_INVALID.into_iter().chain([1.0, f32::MAX]) {
        assert_eq!(d.is_valid(), is_valid_depth_f32(d));
    }
}

#[test]
fn flying_mask_ignores_every_f32_invalid_encoding() -> TestResult {
    // A 1.0 surface with a hole ring around a 1.5 outlier at the centre:
    // the outlier is flagged, the holes are never flagged nor counted.
    for bad in F32_INVALID {
        #[rustfmt::skip]
        let data = vec![
            1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, bad, 1.0, bad, 1.0,
            1.0, 1.0, 1.5, 1.0, 1.0,
            1.0, bad, bad, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let src = Image::<f32, 1>::new(sz(5, 5), data)?;
        let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
        flying_pixel_mask(&src, &mut mask, 0.1, 0.0, 0)?;
        assert_eq!(flagged(&mask), vec![12], "{bad}");
        // 5 valid taps at the centre (4 holes): the holes are not counted.
        flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 6)?;
        assert_eq!(flagged(&mask), vec![12], "{bad}");
        // Every pixel invalid: nothing to flag, even with min_valid > 9.
        let src = Image::<f32, 1>::from_size_val(sz(5, 5), bad)?;
        flying_pixel_mask(&src, &mut mask, 0.0, 0.0, 10)?;
        assert!(flagged(&mask).is_empty(), "{bad}");
    }
    Ok(())
}

#[test]
fn empty_images_are_a_no_op() -> TestResult {
    // Regression: zero-width images panicked in `par_chunks_mut(0)`.
    for size in [sz(0, 5), sz(5, 0), sz(0, 0)] {
        let mut mask = Image::<u8, 1>::from_size_val(size, 0)?;
        let src = Image::<u16, 1>::from_size_val(size, 1)?;
        flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 0)?;
        let mut dst = Image::<u16, 1>::from_size_val(size, 0)?;
        invalidate_masked_depth(&src, &mask, &mut dst)?;
        let src = Image::<f32, 1>::from_size_val(size, 1.0)?;
        flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 0)?;
        let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
        invalidate_masked_depth(&src, &mask, &mut dst)?;
        // Argument checks still run on an empty image.
        assert!(matches!(
            flying_pixel_mask(&src, &mut mask, f32::NAN, 0.0, 0),
            Err(ImageError::InvalidThreshold { .. })
        ));
    }
    Ok(())
}

#[test]
fn flying_mask_rejects_nan_and_negative_thresholds() -> TestResult {
    let src = Image::<u16, 1>::from_size_val(sz(4, 3), 1000)?;
    let src_f32 = Image::<f32, 1>::from_size_val(sz(4, 3), 1.0)?;
    let mut mask = Image::<u8, 1>::from_size_val(sz(4, 3), 7)?;
    for bad in [f32::NAN, -1.0, -0.5e-9, f32::NEG_INFINITY] {
        for (abs_t, rel_t, name) in [(bad, 0.0, "abs_threshold"), (0.0, bad, "rel_threshold")] {
            for result in [
                flying_pixel_mask(&src, &mut mask, abs_t, rel_t, 0),
                flying_pixel_mask(&src_f32, &mut mask, abs_t, rel_t, 0),
            ] {
                match result {
                    Err(ImageError::InvalidThreshold { name: got, value }) => {
                        assert_eq!(got, name);
                        assert_eq!(value.to_bits(), bad.to_bits());
                    }
                    other => panic!("{name} = {bad}: {other:?}"),
                }
            }
            // Rejected before the mask is written.
            assert!(mask.as_slice().iter().all(|&v| v == 7));
        }
    }
    // Zero, -0.0 (== 0) and +inf are usable thresholds.
    for ok in [0.0, -0.0, 1.0, f32::INFINITY] {
        flying_pixel_mask(&src, &mut mask, ok, ok, 0)?;
    }
    // +inf disables the deviation test: only `min_valid` flags.
    let mut data = vec![1000u16; 12];
    data[5] = 9000;
    let src = Image::<u16, 1>::new(sz(4, 3), data)?;
    flying_pixel_mask(&src, &mut mask, f32::INFINITY, 0.0, 0)?;
    assert!(flagged(&mask).is_empty());
    flying_pixel_mask(&src, &mut mask, 0.0, 0.0, 0)?;
    assert_eq!(flagged(&mask), vec![5]);
    Ok(())
}

#[test]
fn depth_ops_reject_size_mismatch() -> TestResult {
    // Same pixel count, different shape.
    let src = Image::<u16, 1>::from_size_val(sz(8, 4), 1)?;
    let mut dst = Image::<u16, 1>::from_size_val(sz(8, 4), 0)?;
    let mut mask = Image::<u8, 1>::from_size_val(sz(4, 8), 0)?;
    assert!(matches!(
        flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 0),
        Err(ImageError::InvalidImageSize(..))
    ));
    let mask = Image::<u8, 1>::from_size_val(sz(4, 8), 0)?;
    assert!(matches!(
        invalidate_masked_depth(&src, &mask, &mut dst),
        Err(ImageError::InvalidImageSize(..))
    ));
    Ok(())
}

// ---- flying-pixel mask ------------------------------------------------------

const STEP_W: usize = 8;
const STEP_H: usize = 5;
const NEAR: u16 = 1000;
const FAR: u16 = 2000;
const ABS: f32 = 100.0;
const REL: f32 = 0.02;

/// Columns 0..4 at `NEAR`, 4..8 at `FAR`: a clean vertical step.
fn step() -> Vec<u16> {
    (0..STEP_W * STEP_H)
        .map(|i| if i % STEP_W < 4 { NEAR } else { FAR })
        .collect()
}

#[test]
fn flying_mask_clean_step_flags_nothing() -> TestResult {
    // Next to the step the window is 6 own-surface + 3 other-surface taps,
    // so the median is the pixel's own depth.
    let src = Image::<u16, 1>::new(sz(STEP_W, STEP_H), step())?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 7)?;
    flying_pixel_mask(&src, &mut mask, ABS, REL, 0)?;
    assert!(flagged(&mask).is_empty());
    Ok(())
}

#[test]
fn flying_mask_flags_lone_mixed_pixel_on_step() -> TestResult {
    // One in-between sample on the near side of the step: window = 5 near,
    // 1 mixed, 3 far -> median NEAR, |1500 - 1000| > max(100, 30).
    // A whole column of mixed samples would be a two-step staircase and
    // flag nothing, which is why the fixture uses a single pixel.
    let mut data = step();
    let at = 2 * STEP_W + 3;
    data[at] = 1500;
    let src = Image::<u16, 1>::new(sz(STEP_W, STEP_H), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, ABS, REL, 0)?;
    assert_eq!(flagged(&mask), vec![at]);
    assert_eq!(mask.as_slice()[at], 255);
    Ok(())
}

#[test]
fn flying_mask_flags_one_pixel_tooth() -> TestResult {
    // A far sample protruding one pixel into the near surface: window =
    // 5 near, 4 far -> median NEAR, |2000 - 1000| > 100. Its neighbours
    // keep a near majority (or a far one on the far side) and stay.
    let mut data = step();
    let at = 2 * STEP_W + 3;
    data[at] = FAR;
    let src = Image::<u16, 1>::new(sz(STEP_W, STEP_H), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, ABS, REL, 0)?;
    assert_eq!(flagged(&mask), vec![at]);
    Ok(())
}

#[test]
fn flying_mask_smooth_ramp_flags_nothing() -> TestResult {
    // Planar ramp, 20 units/column and 10 units/row: interior medians equal
    // the centre; replicated border windows deviate by at most 10.
    let (w, h) = (16, 12);
    let data: Vec<u16> = (0..w * h)
        .map(|i| 1000 + 20 * (i % w) as u16 + 10 * (i / w) as u16)
        .collect();
    let src = Image::<u16, 1>::new(sz(w, h), data.clone())?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, 10.0, 0.0, 9)?;
    assert!(flagged(&mask).is_empty());
    // The border bound is tight: below 10 the replicated corner flags.
    flying_pixel_mask(&src, &mut mask, 9.0, 0.0, 0)?;
    assert!(flagged(&mask).contains(&0));

    let data: Vec<f32> = data.iter().map(|&v| f32::from(v) / 1000.0).collect();
    let src = Image::<f32, 1>::new(sz(w, h), data)?;
    flying_pixel_mask(&src, &mut mask, 0.0, 0.02, 0)?;
    assert!(flagged(&mask).is_empty());
    Ok(())
}

#[test]
fn flying_mask_relative_threshold() -> TestResult {
    // 3 % deviation on a 2000-unit surface: 60 units.
    let mut data = vec![2000u16; 25];
    data[12] = 2060;
    let src = Image::<u16, 1>::new(sz(5, 5), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, 0.0, 0.02, 0)?;
    assert_eq!(flagged(&mask), vec![12]);
    flying_pixel_mask(&src, &mut mask, 0.0, 0.05, 0)?;
    assert!(flagged(&mask).is_empty());
    // The absolute floor wins when it is larger than rel * d.
    flying_pixel_mask(&src, &mut mask, 100.0, 0.02, 0)?;
    assert!(flagged(&mask).is_empty());
    Ok(())
}

#[test]
fn flying_mask_borders_count_replicated_taps() -> TestResult {
    // Only the corner (0, 0) and the top-edge pixel (3, 0) are valid.
    // Corner window rows {0,0,1} x cols {0,0,1}: the corner tap appears 4
    // times. Edge window rows {0,0,1} x cols {2,3,4}: the pixel appears twice.
    let (w, h) = (6, 4);
    let mut data = vec![0u16; w * h];
    data[0] = 1000;
    data[3] = 1000;
    let src = Image::<u16, 1>::new(sz(w, h), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, ABS, REL, 2)?;
    assert!(flagged(&mask).is_empty());
    flying_pixel_mask(&src, &mut mask, ABS, REL, 3)?;
    assert_eq!(flagged(&mask), vec![3]);
    flying_pixel_mask(&src, &mut mask, ABS, REL, 4)?;
    assert_eq!(flagged(&mask), vec![3]);
    flying_pixel_mask(&src, &mut mask, ABS, REL, 5)?;
    assert_eq!(flagged(&mask), vec![0, 3]);
    // Above the tap count every valid pixel is flagged; invalid ones never.
    flying_pixel_mask(&src, &mut mask, ABS, REL, 10)?;
    assert_eq!(flagged(&mask), vec![0, 3]);
    Ok(())
}

#[test]
fn flying_mask_all_invalid_flags_nothing() -> TestResult {
    let src = Image::<u16, 1>::from_size_val(sz(9, 6), 0)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 255)?;
    flying_pixel_mask(&src, &mut mask, 0.0, 0.0, 9)?;
    assert!(flagged(&mask).is_empty());

    let src = Image::<f32, 1>::from_size_val(sz(9, 6), f32::NAN)?;
    flying_pixel_mask(&src, &mut mask, 0.0, 0.0, 9)?;
    assert!(flagged(&mask).is_empty());
    Ok(())
}

#[test]
fn flying_mask_nan_neighbours_are_excluded() -> TestResult {
    // Valid 1.0 m surface with NaN holes around the centre; the centre is a
    // 1.5 m outlier. Its valid window samples: four at 1.0, itself -> flag.
    let n = f32::NAN;
    #[rustfmt::skip]
    let data = vec![
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, n,   1.0, n,   1.0,
        1.0, 1.0, 1.5, 1.0, 1.0,
        1.0, n,   n,   1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let src = Image::<f32, 1>::new(sz(5, 5), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, 0.1, 0.0, 0)?;
    assert_eq!(flagged(&mask), vec![12]);
    // Support test: the centre has 5 valid taps; every other valid pixel
    // has at least 6.
    flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 6)?;
    assert_eq!(flagged(&mask), vec![12]);
    flying_pixel_mask(&src, &mut mask, 1.0, 0.0, 5)?;
    assert!(flagged(&mask).is_empty());
    Ok(())
}

#[test]
fn invalidate_masked_depth_writes_invalid_marker() -> TestResult {
    let mut data = step();
    data[2 * STEP_W + 3] = 1500;
    let src = Image::<u16, 1>::new(sz(STEP_W, STEP_H), data)?;
    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 0)?;
    flying_pixel_mask(&src, &mut mask, ABS, REL, 0)?;
    let mut dst = Image::<u16, 1>::from_size_val(src.size(), 1)?;
    invalidate_masked_depth(&src, &mask, &mut dst)?;
    let mut expect = step();
    expect[2 * STEP_W + 3] = 0;
    assert_eq!(dst.as_slice(), &expect[..]);

    let src = Image::<f32, 1>::new(sz(3, 1), vec![1.0, 2.0, 3.0])?;
    let mask = Image::<u8, 1>::new(sz(3, 1), vec![1, 0, 255])?;
    let mut dst = Image::<f32, 1>::from_size_val(src.size(), 0.0)?;
    invalidate_masked_depth(&src, &mask, &mut dst)?;
    let d = dst.as_slice();
    assert!(d[0].is_nan() && d[1] == 2.0 && d[2].is_nan());
    Ok(())
}

#[test]
fn cuda_validate_dims_empty() {
    use super::cuda_host::validate_dims;

    assert_eq!(validate_dims(0, 0).unwrap(), None);
    assert_eq!(validate_dims(0, 100).unwrap(), None);
    assert_eq!(validate_dims(100, 0).unwrap(), None);
}

#[test]
fn cuda_validate_dims_valid() {
    use super::cuda_host::validate_dims;

    let (w, h, count) = validate_dims(64, 48).unwrap().unwrap();
    assert_eq!(w, 64);
    assert_eq!(h, 48);
    assert_eq!(count, 3072);
}

#[test]
fn cuda_validate_dims_exceeding_i32_pixels() {
    use super::cuda_host::validate_dims;

    // Dimensions that fit in i32 and CUDA grid-Y individually, while total pixel count exceeds i32::MAX.
    // 50,000 * 50,000 = 2,500,000,000 > 2,147,483,647 (i32::MAX).
    let (w, h, count) = validate_dims(50_000, 50_000).unwrap().unwrap();
    assert_eq!(w, 50_000);
    assert_eq!(h, 50_000);
    assert_eq!(count, 2_500_000_000);
}

#[test]
fn cuda_validate_dims_element_count_overflow() {
    use super::cuda_host::{validate_dims, CudaDepthError};

    let err = validate_dims(usize::MAX, 2).unwrap_err();
    assert!(matches!(
        err,
        CudaDepthError::ElementCountOverflow { width, height }
            if width == usize::MAX && height == 2
    ));
}

#[test]
fn cuda_validate_dims_width_near_i32_max() {
    use super::cuda_host::validate_dims;

    let (w, h, count) = validate_dims(i32::MAX as usize, 1).unwrap().unwrap();
    assert_eq!(w, i32::MAX);
    assert_eq!(h, 1);
    assert_eq!(count, i32::MAX as usize);
}

#[test]
fn cuda_validate_dims_width_exceeds_i32() {
    use super::cuda_host::{validate_dims, CudaDepthError};

    let err_w = validate_dims(i32::MAX as usize + 1, 10).unwrap_err();
    assert!(matches!(err_w, CudaDepthError::Cuda(msg) if msg.contains("width exceeds i32")));
}

#[test]
fn cuda_validate_dims_grid_y_boundary() {
    use super::cuda_host::{validate_dims, CudaDepthError, MAX_GRID_DIM_Y, MAX_LAUNCH_HEIGHT};

    // Maximum supported height: 65,535 * 8 = 524,280 rows.
    let (w, h, count) = validate_dims(1, MAX_LAUNCH_HEIGHT).unwrap().unwrap();
    assert_eq!(w, 1);
    assert_eq!(h, MAX_LAUNCH_HEIGHT as i32);
    assert_eq!(count, MAX_LAUNCH_HEIGHT);

    // First unsupported height: 524,281 rows -> div_ceil(8) = 65,536 > 65,535.
    let err = validate_dims(1, MAX_LAUNCH_HEIGHT + 1).unwrap_err();
    assert!(matches!(
        err,
        CudaDepthError::HeightExceedsGridLimit {
            height,
            max_height,
            max_grid_y,
        } if height == MAX_LAUNCH_HEIGHT + 1
            && max_height == MAX_LAUNCH_HEIGHT
            && max_grid_y == MAX_GRID_DIM_Y
    ));
}

#[test]
fn cuda_check_slice_large_buffer() {
    use super::cuda_host::CudaDepthError;

    // Verify check_slice works with large element counts exceeding i32::MAX without allocating.
    let need = 2_500_000_000;
    assert!(CudaDepthError::check_slice("src", need, need).is_ok());
    let err = CudaDepthError::check_slice("src", need - 1, need).unwrap_err();
    assert!(matches!(
        err,
        CudaDepthError::SliceTooSmall {
            what: "src",
            got,
            need: n
        } if got == need - 1 && n == need
    ));
}

#[test]
fn cuda_kernel_src_64bit_indexing() {
    use super::cuda_host::{kernel_src, Kind, F32_PRELUDE, U16_PRELUDE};

    let (_mask_name, mask_src) = kernel_src("u16", U16_PRELUDE, Kind::FlyingMask);
    assert!(
        mask_src.contains("size_t idx = ((size_t)sy * w + sx) * 1 + c;"),
        "median_tile should use 64-bit size_t indexing"
    );
    assert!(
        mask_src.contains("size_t idx = (size_t)y * w + x;"),
        "flying_pixel_mask should use 64-bit size_t indexing"
    );
    assert!(
        !mask_src.contains("src[y * w + x]"),
        "flying_pixel_mask should not use 32-bit indexing for src"
    );
    assert!(
        !mask_src.contains("mask[y * w + x]"),
        "flying_pixel_mask should not use 32-bit indexing for mask"
    );
    assert!(mask_src.contains("long long x = (long long)blockIdx.x"));
    assert!(mask_src.contains("long long x0 = (long long)blockIdx.x"));
    assert!(mask_src.contains("long long sx = min(max(x0"));
    assert!(mask_src.contains("long long sy = min(max(y"));

    let (_rem_name, rem_src) = kernel_src("u16", U16_PRELUDE, Kind::RemoveFlagged);
    assert!(
        rem_src.contains("size_t i = (size_t)y * w + x;"),
        "remove_flagged should use 64-bit size_t indexing"
    );
    assert!(
        !rem_src.contains("int i = y * w + x;"),
        "remove_flagged should not use 32-bit indexing"
    );
    assert!(rem_src.contains("long long x = (long long)blockIdx.x"));
    assert!(rem_src.contains("long long y = (long long)blockIdx.y"));

    // Also verify f32
    let (_mask_f32_name, mask_f32_src) = kernel_src("f32", F32_PRELUDE, Kind::FlyingMask);
    assert!(mask_f32_src.contains("size_t idx = ((size_t)sy * w + sx) * 1 + c;"));
    assert!(mask_f32_src.contains("size_t idx = (size_t)y * w + x;"));
    let (_rem_f32_name, rem_f32_src) = kernel_src("f32", F32_PRELUDE, Kind::RemoveFlagged);
    assert!(rem_f32_src.contains("size_t i = (size_t)y * w + x;"));
}
