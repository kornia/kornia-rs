use kornia_image::{color_spaces::Uyvy8, Image, ImageError, ImageSize};
use kornia_imgproc::{
    color::rgb_from_uyvy,
    interpolation::InterpolationMode,
    resize::{resize_fast_u8, resize_fast_uyvy},
};

fn sz(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

/// Independent reference: split UYVY into planar Y (`W×H`), U (`W/2×H`),
/// V (`W/2×H`), resize each plane with `resize_fast_u8::<1>`, and repack.
fn reference_planar_uyvy_resize(
    src: &Uyvy8,
    dst_size: ImageSize,
    mode: InterpolationMode,
) -> Result<Uyvy8, ImageError> {
    let (sw, sh) = (src.width(), src.height());
    let (dw, dh) = (dst_size.width, dst_size.height);
    let scw = sw / 2;
    let dcw = dw / 2;

    let mut sy = vec![0u8; sw * sh];
    let mut su = vec![0u8; scw * sh];
    let mut sv = vec![0u8; scw * sh];
    let bytes = src.as_slice();
    for r in 0..sh {
        for m in 0..scw {
            let base = (r * sw + m * 2) * 2;
            su[r * scw + m] = bytes[base];
            sy[r * sw + m * 2] = bytes[base + 1];
            sv[r * scw + m] = bytes[base + 2];
            sy[r * sw + m * 2 + 1] = bytes[base + 3];
        }
    }

    let y_src = Image::<u8, 1>::new(sz(sw, sh), sy)?;
    let u_src = Image::<u8, 1>::new(sz(scw, sh), su)?;
    let v_src = Image::<u8, 1>::new(sz(scw, sh), sv)?;

    let mut y_dst = Image::<u8, 1>::from_size_val(sz(dw, dh), 0)?;
    let mut u_dst = Image::<u8, 1>::from_size_val(sz(dcw, dh), 0)?;
    let mut v_dst = Image::<u8, 1>::from_size_val(sz(dcw, dh), 0)?;

    resize_fast_u8::<1>(&y_src, &mut y_dst, mode)?;
    resize_fast_u8::<1>(&u_src, &mut u_dst, mode)?;
    resize_fast_u8::<1>(&v_src, &mut v_dst, mode)?;

    let mut out = vec![0u8; dw * dh * 2];
    let (yd, ud, vd) = (y_dst.as_slice(), u_dst.as_slice(), v_dst.as_slice());
    for r in 0..dh {
        for m in 0..dcw {
            let base = (r * dw + m * 2) * 2;
            out[base] = ud[r * dcw + m];
            out[base + 1] = yd[r * dw + m * 2];
            out[base + 2] = vd[r * dcw + m];
            out[base + 3] = yd[r * dw + m * 2 + 1];
        }
    }
    Uyvy8::from_size_vec(dst_size, out)
}

fn synthetic_uyvy(width: usize, height: usize) -> Uyvy8 {
    let mut state: u64 = 0x517c_c1b7_2722_0a95 ^ ((width as u64) << 32) ^ height as u64;
    let data: Vec<u8> = (0..width * height * 2)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        })
        .collect();
    Uyvy8::from_size_vec(sz(width, height), data).unwrap()
}

#[test]
fn parity_against_planar_reference_all_modes_and_ratios() -> Result<(), ImageError> {
    let modes = [
        InterpolationMode::Nearest,
        InterpolationMode::Bilinear,
        InterpolationMode::Bicubic,
        InterpolationMode::Lanczos,
    ];
    let cases = [
        // Downscale (2x, non-integer, non-square)
        (sz(16, 12), sz(8, 6)),
        (sz(38, 25), sz(14, 11)),
        (sz(64, 48), sz(20, 32)),
        // Upscale (2x, non-integer, non-square)
        (sz(8, 6), sz(16, 12)),
        (sz(10, 7), sz(26, 19)),
        // Mixed: upscale width, downscale height (and vice versa)
        (sz(12, 24), sz(28, 10)),
        (sz(28, 10), sz(12, 24)),
        // Minimum valid bilinear source (chroma width = 2, height = 2)
        (sz(4, 2), sz(8, 4)),
        (sz(4, 2), sz(2, 1)),
        // Same-size copy
        (sz(18, 13), sz(18, 13)),
        // Multi-chunk height (> MIN_ROWS_PER_SPLIT = 16) to exercise parallel scheduling and row cache
        (sz(72, 45), sz(48, 37)),
        (sz(48, 37), sz(72, 61)),
    ];

    for (src_size, dst_size) in cases {
        let src = synthetic_uyvy(src_size.width, src_size.height);
        for mode in modes {
            let expected = reference_planar_uyvy_resize(&src, dst_size, mode)?;
            let mut dst = Uyvy8::from_size_val(dst_size, 0xA5)?;
            resize_fast_uyvy(&src, &mut dst, mode)?;
            assert_eq!(
                dst.as_slice(),
                expected.as_slice(),
                "mismatch for {src_size} -> {dst_size} ({mode:?})"
            );
        }
    }
    Ok(())
}

/// Widths around every SIMD step, at exactly half and double size and at ratios
/// off by one luma pair, with sources of noise and of saturated samples.
#[test]
fn parity_at_simd_step_widths() -> Result<(), ImageError> {
    for w in [4, 6, 14, 16, 18, 30, 32, 34, 62, 64, 66, 130] {
        for (src_size, dst_size) in [
            (sz(2 * w, 10), sz(w, 5)),
            (sz(w, 5), sz(2 * w, 10)),
            (sz(2 * w + 2, 10), sz(w, 5)),
            (sz(2 * w, 11), sz(w, 5)),
            (sz(5 * w, 9), sz(w, 4)),
        ] {
            let noise = synthetic_uyvy(src_size.width, src_size.height);
            let saturated = noise
                .as_slice()
                .iter()
                .map(|&b| if b > 127 { 255 } else { 0 });
            let saturated = Uyvy8::from_size_vec(src_size, saturated.collect())?;
            for src in [&noise, &saturated] {
                for mode in [
                    InterpolationMode::Nearest,
                    InterpolationMode::Bilinear,
                    InterpolationMode::Bicubic,
                    InterpolationMode::Lanczos,
                ] {
                    let expected = reference_planar_uyvy_resize(src, dst_size, mode)?;
                    let mut dst = Uyvy8::from_size_val(dst_size, 0xA5)?;
                    resize_fast_uyvy(src, &mut dst, mode)?;
                    assert_eq!(
                        dst.as_slice(),
                        expected.as_slice(),
                        "{src_size} -> {dst_size} ({mode:?})"
                    );
                }
            }
        }
    }
    Ok(())
}

/// `Bilinear` at exactly half size is the rounded mean of each component's 2x2
/// block. The luma blocks take every sum of four samples, 0 to 1020.
#[test]
fn bilinear_half_size_is_the_rounded_block_mean() -> Result<(), ImageError> {
    let (w, h) = (2048, 4);
    // The four samples of block column `k` are `(k + i) / 4`, `i` in 0..4: they sum to `k`.
    let sample = |x: usize, y: usize| ((x / 2 + x % 2 + y % 2 * 2) / 4).min(255) as u8;
    let mut data = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        for m in 0..w / 2 {
            let (u, v) = (sample(m, y), 255 - sample(m, y));
            data.extend([u, sample(2 * m, y), v, sample(2 * m + 1, y)]);
        }
    }
    let src = Uyvy8::from_size_vec(sz(w, h), data)?;
    let mut dst = Uyvy8::from_size_val(sz(w / 2, h / 2), 0)?;
    resize_fast_uyvy(&src, &mut dst, InterpolationMode::Bilinear)?;
    let mean = |i: [usize; 4]| {
        let sum: u32 = i.iter().map(|&i| src.as_slice()[i] as u32).sum();
        ((sum + 2) / 4) as u8
    };
    for (i, px) in dst.as_slice().as_chunks::<4>().0.iter().enumerate() {
        let (y, m) = (i / (w / 4), i % (w / 4));
        let (a, b) = (2 * y * w * 2 + m * 8, (2 * y + 1) * w * 2 + m * 8);
        let want =
            [(0, 4), (1, 3), (2, 6), (5, 7)].map(|(j, k)| mean([a + j, a + k, b + j, b + k]));
        assert_eq!(px, &want, "row {y}, group {m}");
    }

    // Exercise the parallel branch of `pyrdown_2x` (dst >= 256 KiB = 512x256 UYVY).
    let large_src = synthetic_uyvy(1024, 512);
    let large_dst_size = sz(512, 256);
    let expected =
        reference_planar_uyvy_resize(&large_src, large_dst_size, InterpolationMode::Bilinear)?;
    let mut large_dst = Uyvy8::from_size_val(large_dst_size, 0xA5)?;
    resize_fast_uyvy(&large_src, &mut large_dst, InterpolationMode::Bilinear)?;
    assert_eq!(large_dst.as_slice(), expected.as_slice());
    Ok(())
}

#[test]
fn narrow_two_pixel_source_supported_for_nearest_bicubic_lanczos() -> Result<(), ImageError> {
    for (src_size, dst_sizes) in [
        (sz(2, 3), [sz(2, 3), sz(6, 5), sz(2, 1)]),
        (sz(4, 1), [sz(8, 4), sz(4, 1), sz(2, 3)]),
        (sz(2, 1), [sz(6, 4), sz(2, 1), sz(4, 2)]),
    ] {
        let src = synthetic_uyvy(src_size.width, src_size.height);
        for mode in [
            InterpolationMode::Nearest,
            InterpolationMode::Bicubic,
            InterpolationMode::Lanczos,
        ] {
            for dst_size in dst_sizes {
                let expected = reference_planar_uyvy_resize(&src, dst_size, mode)?;
                let mut dst = Uyvy8::from_size_val(dst_size, 0)?;
                resize_fast_uyvy(&src, &mut dst, mode)?;
                assert_eq!(
                    dst.as_slice(),
                    expected.as_slice(),
                    "{src_size} -> {dst_size} ({mode:?})"
                );
            }
        }
    }
    Ok(())
}

/// A step at luma column 65,536 stays in place, so no column index wraps at 16
/// bits. Luma passes that limit in both widths, chroma only in the wider one.
/// The columns around the step are checked against the planar reference.
#[test]
fn sources_wider_than_u16_columns() -> Result<(), ImageError> {
    const STEP: usize = 65_536;
    for src_w in [70_000, 140_000] {
        let row = (0..src_w * 2).map(|i| if i < STEP * 2 { 50 } else { 200 });
        let src = Uyvy8::from_size_vec(sz(src_w, 2), row.clone().chain(row).collect())?;
        for mode in [
            InterpolationMode::Nearest,
            InterpolationMode::Bilinear,
            InterpolationMode::Bicubic,
            InterpolationMode::Lanczos,
        ] {
            let dst_w = src_w / 10;
            let mut dst = Uyvy8::from_size_val(sz(dst_w, 2), 0)?;
            resize_fast_uyvy(&src, &mut dst, mode)?;
            let expected = reference_planar_uyvy_resize(&src, sz(dst_w, 2), mode)?;
            assert!(
                dst.as_slice() == expected.as_slice(),
                "reference, {src_w} {mode:?}"
            );
            for (y, row) in dst.as_slice().chunks_exact(dst_w * 2).enumerate() {
                // The widest kernel mixes both sides within 8 columns of the step.
                let (left, right) = (&row[..(STEP / 10 - 8) * 2], &row[(STEP / 10 + 8) * 2..]);
                assert!(
                    left.iter().all(|&b| b == 50),
                    "left, {src_w} row {y} {mode:?}"
                );
                assert!(
                    right.iter().all(|&b| b == 200),
                    "right, {src_w} row {y} {mode:?}"
                );
            }
        }
    }
    Ok(())
}

/// The vertical kernel has more taps than the source has rows: taps past the top
/// or bottom repeat the edge row, and up to all source rows are held at once.
#[test]
fn fewer_source_rows_than_vertical_taps() -> Result<(), ImageError> {
    for (src_size, dst_size) in [
        (sz(16, 90), sz(12, 1)),
        (sz(16, 90), sz(12, 2)),
        (sz(16, 7), sz(20, 3)),
        (sz(16, 3), sz(8, 40)),
    ] {
        let src = synthetic_uyvy(src_size.width, src_size.height);
        for mode in [InterpolationMode::Bicubic, InterpolationMode::Lanczos] {
            let expected = reference_planar_uyvy_resize(&src, dst_size, mode)?;
            let mut dst = Uyvy8::from_size_val(dst_size, 0xA5)?;
            resize_fast_uyvy(&src, &mut dst, mode)?;
            assert_eq!(
                dst.as_slice(),
                expected.as_slice(),
                "{src_size} -> {dst_size} ({mode:?})"
            );
        }
    }
    Ok(())
}

#[test]
fn bilinear_rejects_degenerate_chroma_or_height() -> Result<(), ImageError> {
    // 2x2 has chroma width 1 (< 2), 4x1 has height 1 (< 2).
    for (src_size, dst_size) in [
        (sz(2, 2), sz(4, 4)),
        (sz(2, 2), sz(2, 2)),
        (sz(2, 6), sz(4, 4)),
        (sz(4, 1), sz(4, 2)),
        (sz(8, 1), sz(4, 4)),
    ] {
        let src = synthetic_uyvy(src_size.width, src_size.height);
        let mut dst = Uyvy8::from_size_val(dst_size, 0x55)?;
        let err = resize_fast_uyvy(&src, &mut dst, InterpolationMode::Bilinear).unwrap_err();
        assert!(
            matches!(err, ImageError::InvalidImageSize(w, h, 4, 2) if w == src_size.width && h == src_size.height),
            "unexpected error for {src_size} -> {dst_size}: {err:?}"
        );
        // Validation must run before mutating dst.
        assert!(dst.as_slice().iter().all(|&b| b == 0x55));
    }
    Ok(())
}

#[test]
fn empty_images_and_invalid_uyvy_construction() -> Result<(), ImageError> {
    // Odd widths and mismatched lengths are rejected at the Uyvy8 boundary.
    assert!(matches!(
        Uyvy8::from_size_vec(sz(3, 4), vec![0u8; 3 * 4 * 2]),
        Err(ImageError::InvalidImageSize(..))
    ));
    assert!(matches!(
        Uyvy8::from_size_val(sz(5, 2), 0),
        Err(ImageError::InvalidImageSize(..))
    ));
    assert!(matches!(
        Uyvy8::from_size_vec(sz(4, 4), vec![0u8; 4 * 4 * 2 - 2]),
        Err(ImageError::InvalidImageSize(..))
    ));

    let non_empty = synthetic_uyvy(8, 6);
    let empty_w = Uyvy8::from_size_vec(sz(0, 6), vec![])?;
    let empty_h = Uyvy8::from_size_vec(sz(8, 0), vec![])?;

    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Bilinear,
        InterpolationMode::Bicubic,
        InterpolationMode::Lanczos,
    ] {
        // Empty destination is a no-op (even if source is empty or tiny).
        let mut dst_empty_w = Uyvy8::from_size_vec(sz(0, 4), vec![])?;
        let mut dst_empty_h = Uyvy8::from_size_vec(sz(4, 0), vec![])?;
        resize_fast_uyvy(&non_empty, &mut dst_empty_w, mode)?;
        resize_fast_uyvy(&non_empty, &mut dst_empty_h, mode)?;
        resize_fast_uyvy(&empty_w, &mut dst_empty_w, mode)?;

        // Empty source with non-empty destination returns a typed error.
        let mut dst = Uyvy8::from_size_val(sz(4, 4), 0)?;
        assert!(matches!(
            resize_fast_uyvy(&empty_w, &mut dst, mode),
            Err(ImageError::InvalidImageSize(..))
        ));
        assert!(matches!(
            resize_fast_uyvy(&empty_h, &mut dst, mode),
            Err(ImageError::InvalidImageSize(..))
        ));
    }
    Ok(())
}

#[test]
fn constant_field_and_rgb_decode_round_trip() -> Result<(), ImageError> {
    // Constant color in UYVY (BT.601 limited: Y=180, U=96, V=168) must stay
    // exact across every interpolation mode and decode identically to RGB.
    let (sw, sh) = (32, 24);
    let (dw, dh) = (16, 12);
    let mut src_bytes = Vec::with_capacity(sw * sh * 2);
    for _ in 0..(sw * sh / 2) {
        src_bytes.extend_from_slice(&[96, 180, 168, 180]);
    }
    let src = Uyvy8::from_size_vec(sz(sw, sh), src_bytes)?;

    let mut expected_rgb = Image::<u8, 3>::from_size_val(sz(sw, sh), 0)?;
    rgb_from_uyvy(src.as_slice(), &mut expected_rgb)?;
    let ref_px = &expected_rgb.as_slice()[..3];

    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Bilinear,
        InterpolationMode::Bicubic,
        InterpolationMode::Lanczos,
    ] {
        let mut dst = Uyvy8::from_size_val(sz(dw, dh), 0)?;
        resize_fast_uyvy(&src, &mut dst, mode)?;
        for px in dst.as_slice().as_chunks::<4>().0 {
            assert_eq!(px, &[96, 180, 168, 180], "constant drift in {mode:?}");
        }
        let mut dst_rgb = Image::<u8, 3>::from_size_val(sz(dw, dh), 0)?;
        rgb_from_uyvy(dst.as_slice(), &mut dst_rgb)?;
        for px in dst_rgb.as_slice().as_chunks::<3>().0 {
            assert_eq!(px, ref_px, "decoded RGB mismatch in {mode:?}");
        }
    }

    // Smooth vertical+horizontal luma/chroma gradient: resized UYVY decoded to RGB
    // stays monotonic and free of channel-swap artifacts.
    let mut grad = vec![0u8; 64 * 48 * 2];
    for r in 0..48 {
        let y_val = (32 + r * 4) as u8;
        for m in 0..32 {
            let u_val = (80 + m * 3) as u8;
            let v_val = (176 - m * 3) as u8;
            let base = (r * 64 + m * 2) * 2;
            grad[base] = u_val;
            grad[base + 1] = y_val;
            grad[base + 2] = v_val;
            grad[base + 3] = y_val;
        }
    }
    let grad_src = Uyvy8::from_size_vec(sz(64, 48), grad)?;
    let mut grad_dst = Uyvy8::from_size_val(sz(32, 24), 0)?;
    resize_fast_uyvy(&grad_src, &mut grad_dst, InterpolationMode::Bilinear)?;
    let mut grad_rgb = Image::<u8, 3>::from_size_val(sz(32, 24), 0)?;
    rgb_from_uyvy(grad_dst.as_slice(), &mut grad_rgb)?;
    // Top row must be darker than bottom row in green channel (dominated by Y).
    let top_g = grad_rgb.as_slice()[1];
    let bot_g = grad_rgb.as_slice()[(23 * 32) * 3 + 1];
    assert!(
        bot_g > top_g + 100,
        "expected vertical luma gradient preserved: top_g={top_g}, bot_g={bot_g}"
    );
    Ok(())
}

/// Concrete expected UYVY bytes for `synthetic_uyvy(8, 6)` resized to `4x4`
/// across all four interpolation modes, plus an upscale (`4x4 -> 8x6`) check.
/// Guards against accidental channel swaps or coordinate-grid drift even if
/// another internal resize path changes.
///
/// The `Nearest` and `Bilinear` arrays are pinned external reference vectors.
/// The `Bicubic` and `Lanczos` arrays pin this implementation's own Q14 values
/// with clamped borders, verified within 1 LSB of a floating-point reference.
#[test]
fn known_values_match_reference() -> Result<(), ImageError> {
    const DOWN_8X6_4X4_NEAREST: [u8; 32] = [
        151, 108, 153, 134, 214, 171, 77, 90, 119, 234, 233, 212, 87, 65, 79, 60, 118, 27, 57, 183,
        29, 225, 229, 113, 10, 157, 10, 209, 10, 152, 144, 20,
    ];
    const DOWN_8X6_4X4_BILINEAR_REF: [u8; 32] = [
        80, 94, 96, 180, 203, 86, 158, 120, 103, 185, 162, 166, 158, 46, 87, 123, 67, 86, 109, 120,
        85, 202, 174, 98, 34, 119, 102, 166, 64, 108, 123, 99,
    ];
    const DOWN_8X6_4X4_BICUBIC: [u8; 32] = [
        78, 115, 102, 164, 199, 77, 152, 132, 107, 173, 140, 162, 149, 68, 98, 125, 73, 101, 122,
        113, 88, 182, 166, 98, 39, 128, 108, 149, 55, 119, 121, 97,
    ];
    const DOWN_8X6_4X4_LANCZOS: [u8; 32] = [
        73, 120, 103, 165, 204, 67, 158, 138, 108, 173, 138, 167, 150, 65, 94, 128, 77, 98, 124,
        109, 93, 191, 166, 91, 38, 131, 103, 146, 55, 117, 118, 98,
    ];
    const UP_4X4_8X6_BILINEAR_REF: [u8; 96] = [
        186, 71, 212, 91, 186, 132, 169, 129, 185, 83, 82, 75, 184, 104, 38, 119, 178, 147, 107,
        160, 183, 187, 109, 168, 192, 105, 112, 96, 197, 141, 113, 163, 146, 189, 26, 201, 164,
        226, 62, 202, 198, 129, 133, 115, 216, 160, 168, 182, 55, 56, 120, 93, 102, 167, 113, 183,
        197, 140, 98, 109, 244, 90, 91, 80, 77, 79, 90, 98, 102, 136, 91, 147, 152, 130, 91, 100,
        177, 55, 92, 33, 122, 135, 36, 130, 117, 120, 55, 116, 107, 117, 93, 91, 102, 37, 112, 10,
    ];

    let src_down = synthetic_uyvy(8, 6);
    let mut dst_down = Uyvy8::from_size_val(sz(4, 4), 0)?;

    resize_fast_uyvy(&src_down, &mut dst_down, InterpolationMode::Nearest)?;
    assert_eq!(dst_down.as_slice(), &DOWN_8X6_4X4_NEAREST);

    resize_fast_uyvy(&src_down, &mut dst_down, InterpolationMode::Bilinear)?;
    for (i, (&got, &want)) in dst_down
        .as_slice()
        .iter()
        .zip(&DOWN_8X6_4X4_BILINEAR_REF)
        .enumerate()
    {
        assert!(
            got.abs_diff(want) <= 1,
            "8x6->4x4 bilinear byte {i}: got {got}, ref {want}"
        );
    }

    resize_fast_uyvy(&src_down, &mut dst_down, InterpolationMode::Bicubic)?;
    assert_eq!(dst_down.as_slice(), &DOWN_8X6_4X4_BICUBIC);

    resize_fast_uyvy(&src_down, &mut dst_down, InterpolationMode::Lanczos)?;
    assert_eq!(dst_down.as_slice(), &DOWN_8X6_4X4_LANCZOS);

    let src_up = synthetic_uyvy(4, 4);
    let mut dst_up = Uyvy8::from_size_val(sz(8, 6), 0)?;
    resize_fast_uyvy(&src_up, &mut dst_up, InterpolationMode::Bilinear)?;
    for (i, (&got, &want)) in dst_up
        .as_slice()
        .iter()
        .zip(&UP_4X4_8X6_BILINEAR_REF)
        .enumerate()
    {
        assert!(
            got.abs_diff(want) <= 1,
            "4x4->8x6 bilinear byte {i}: got {got}, ref {want}"
        );
    }

    Ok(())
}
