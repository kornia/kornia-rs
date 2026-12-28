use super::{
    check_offsets, check_taps, is_full_box, launch_morphology_u8_cuda, morph_sep_src, MorphBorder,
    MorphOp, MORPH_MAX_OFFSET, SEP_MAX_UNROLLED,
};
use crate::cuda::color::test_utils::{default_stream, pattern_u8};
use cudarc::driver::{CudaContext, CudaStream};
use std::sync::Arc;

/// Runs `op` on a one-channel `pattern_u8` image on the device with replicate
/// borders and compares it with a host fold over the same taps.
fn assert_matches_host(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    (w, h): (usize, usize),
    taps: &[i32],
    op: MorphOp,
) {
    assert_matches_host_on(ctx, stream, (w, h), &pattern_u8(w * h), taps, op);
}

/// As [`assert_matches_host`], on the image `src`. A constant expected output
/// could not catch a missing tap, so it is refused.
fn assert_matches_host_on(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    (w, h): (usize, usize),
    src: &[u8],
    taps: &[i32],
    op: MorphOp,
) {
    let d_src = stream.clone_htod(src).unwrap();
    let cval = stream.clone_htod(&[0u8]).unwrap();
    let mut d_dst = stream.alloc_zeros::<u8>(w * h).unwrap();
    launch_morphology_u8_cuda(
        ctx,
        stream,
        &d_src,
        &mut d_dst,
        w as u32,
        h as u32,
        1,
        taps,
        &cval,
        op,
        MorphBorder::Replicate,
        None,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let clamp = |v: i64, len: usize| v.clamp(0, len as i64 - 1) as usize;
    let (init, fold): (u8, fn(u8, u8) -> u8) = match op {
        MorphOp::Dilate => (0, u8::max),
        MorphOp::Erode => (255, u8::min),
    };
    let mut expected = vec![init; w * h];
    for y in 0..h {
        for x in 0..w {
            for tap in taps.chunks_exact(2) {
                let sy = clamp(y as i64 + i64::from(tap[0]), h);
                let sx = clamp(x as i64 + i64::from(tap[1]), w);
                expected[y * w + x] = fold(expected[y * w + x], src[sy * w + sx]);
            }
        }
    }
    assert!(
        expected.iter().any(|&v| v != expected[0]),
        "constant expected output, {w}x{h} {op:?}"
    );
    let got = stream.clone_dtoh(&d_dst).unwrap();
    let mismatch = got.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(mismatch, None, "first wrong pixel index, {w}x{h} {op:?}");
}

/// With every `dx` negative, the last word of a row is readable but must
/// not be stored as a word: it would spill into the next row. The image is
/// wide so that a row's end runs in a later block than the next row's
/// start; on a narrow image the owning thread overwrites the spill.
#[test]
fn shifted_box_row_pass_stays_in_its_row() {
    let stream = default_stream();
    let taps: Vec<i32> = (-7..=-3).flat_map(|dx| [0, dx]).collect();
    assert_matches_host(
        stream.context(),
        &stream,
        (65537, 64),
        &taps,
        MorphOp::Dilate,
    );
}

/// Both kernel caches are keyed by context: the same elements work on a
/// second device after being compiled on the first.
#[test]
fn cached_kernels_are_per_device() {
    if CudaContext::device_count().unwrap() < 2 {
        eprintln!("skipped: needs two CUDA devices");
        return;
    }
    // A 1x5 box takes the separable path, a 3x1 column the baked one.
    let row: Vec<i32> = (-2..=2).flat_map(|dx| [0, dx]).collect();
    let column: Vec<i32> = (-1..=1).flat_map(|dy| [dy, 0]).collect();
    for ordinal in 0..2 {
        let ctx = CudaContext::new(ordinal).unwrap();
        let stream = ctx.default_stream();
        assert_matches_host(&ctx, &stream, (32, 16), &row, MorphOp::Dilate);
        assert_matches_host(&ctx, &stream, (32, 16), &column, MorphOp::Dilate);
    }
}

#[test]
fn taps_must_be_one_or_more_pairs() {
    assert!(check_taps(&[]).is_err());
    assert!(check_taps(&[0]).is_err());
    assert!(check_taps(&[0, 0, 1]).is_err());
    assert!(check_taps(&[0, 0]).is_ok());
}

/// Without taps the launcher returns an error and leaves `dst` alone, for
/// both the one-channel and the multi-channel kernel.
#[test]
fn launch_without_taps_errors_and_keeps_dst() {
    let stream = default_stream();
    let (w, h) = (8, 6);
    for channels in [1, 3] {
        let n = w * h * channels;
        let d_src = stream.clone_htod(&pattern_u8(n)).unwrap();
        let cval = stream.clone_htod(&vec![9u8; channels]).unwrap();
        let mut d_dst = stream.clone_htod(&vec![7u8; n]).unwrap();
        for op in [MorphOp::Dilate, MorphOp::Erode] {
            let result = launch_morphology_u8_cuda(
                stream.context(),
                &stream,
                &d_src,
                &mut d_dst,
                w as u32,
                h as u32,
                channels as u32,
                &[],
                &cval,
                op,
                MorphBorder::Constant,
                None,
            );
            assert!(result.is_err(), "C={channels} {op:?}");
        }
        stream.synchronize().unwrap();
        assert_eq!(stream.clone_dtoh(&d_dst).unwrap(), vec![7u8; n]);
    }
}

#[test]
fn offsets_that_could_overflow_are_refused() {
    let max = MORPH_MAX_OFFSET;
    for far in [i32::MIN, i32::MAX - 1024, i32::MAX, max + 1, -max - 1] {
        assert!(check_offsets(&[0, far], 8, 8).is_err(), "dx {far}");
        assert!(check_offsets(&[far, 0], 8, 8).is_err(), "dy {far}");
    }
    assert!(check_offsets(&[-max, max, 16, -16], 8, 8).is_ok());
    // On an image near the `int` limit even a small offset has no room.
    assert!(check_offsets(&[0, 1], i32::MAX as u32, 1).is_err());
}

#[test]
fn full_box_rejects_huge_extents_without_overflow() {
    let taps = [4, 0, 0, i32::MAX, 0, 0];
    assert!(!is_full_box(&taps, (0, 4, 0, i32::MAX)));
    let taps = [i32::MIN, i32::MIN, i32::MAX, i32::MAX];
    let ext = (i32::MIN, i32::MAX, i32::MIN, i32::MAX);
    assert!(!is_full_box(&taps, ext));
}

#[test]
fn full_box_needs_every_offset_once() {
    let ext = (-1, 1, -2, 2);
    let mut taps: Vec<i32> = (-1..=1)
        .flat_map(|dy| (-2..=2).flat_map(move |dx| [dy, dx]))
        .collect();
    assert!(is_full_box(&taps, ext));

    // Same tap count, but the centre is replaced by a repeat of (0, 1).
    let centre = taps.chunks_exact(2).position(|p| p == [0, 0]).unwrap();
    taps[2 * centre + 1] = 1;
    assert!(!is_full_box(&taps, ext));
}

/// Full box with rows `dy` and columns `dx`, as `(dy, dx)` pairs.
fn box_taps(dy: std::ops::RangeInclusive<i32>, dx: std::ops::RangeInclusive<i32>) -> Vec<i32> {
    dy.flat_map(|y| dx.clone().flat_map(move |x| [y, x]))
        .collect()
}

/// Mostly 128, with sparse peaks above and dips below at hashed positions, so
/// a max or min over a long box still varies from pixel to pixel. On
/// `pattern_u8` a 1x1025 box gives 255 or 0 almost everywhere.
fn sparse_extremes(len: usize) -> Vec<u8> {
    (0..len as u32)
        .map(|i| {
            let h = i.wrapping_mul(0x9E37_79B1);
            match h >> 25 {
                0 => 129 + (h % 127) as u8,
                1 => (h % 128) as u8,
                _ => 128,
            }
        })
        .collect()
}

/// A ramp along `x + y`, rising or falling one step per 5 pixels: the max and
/// min over a box sit on its edges, so a dropped first or last tap changes
/// the output.
fn ramp((w, h): (usize, usize), falling: bool) -> Vec<u8> {
    (0..w * h)
        .map(|i| {
            let v = ((i % w + i / w) / 5 % 256) as u8;
            if falling {
                255 - v
            } else {
                v
            }
        })
        .collect()
}

/// Boxes at and past `SEP_MAX_UNROLLED`. Side 65 is the last unrolled one and
/// 66 the first looped one. Sides 67 to 70 end the row loop with each tail
/// length (side mod 4); the odd image width puts row starts at every word
/// alignment; one-sided offsets shift the window off the centre. Each box runs
/// on sparse extremes (taps inside the box) and on rising and falling ramps
/// (its first and last taps). Both passes must equal the host fold.
#[test]
fn boxes_above_the_unroll_limit_match_host() {
    let stream = default_stream();
    let ctx = stream.context();
    let rows = [
        -32..=32,
        -33..=32,
        -33..=33,
        -34..=33,
        -34..=34,
        -35..=34,
        10..=90,
        -90..=-10,
    ];
    let mut cases: Vec<((usize, usize), Vec<i32>)> = rows
        .into_iter()
        .map(|dx| ((301, 7), box_taps(0..=0, dx)))
        .collect();
    cases.extend([
        ((64, 200), box_taps(-32..=32, 0..=0)),
        ((64, 200), box_taps(-33..=32, 0..=0)),
        ((1201, 3), box_taps(0..=0, -512..=512)),
        ((64, 1100), box_taps(-512..=512, 0..=0)),
        ((160, 120), box_taps(-34..=34, -35..=34)),
    ]);
    for op in [MorphOp::Dilate, MorphOp::Erode] {
        for (size, taps) in &cases {
            let n = size.0 * size.1;
            for src in [sparse_extremes(n), ramp(*size, false), ramp(*size, true)] {
                assert_matches_host_on(ctx, &stream, *size, &src, taps, op);
            }
        }
    }
}

/// The generated source loops from side 66 on, and stays no longer than at
/// the limit (fully unrolled, a 1x1024 box took ~10 s in NVRTC).
#[test]
fn separable_source_loops_past_the_unroll_limit() {
    let half = SEP_MAX_UNROLLED as i32 / 2;
    assert_eq!(2 * half + 1, SEP_MAX_UNROLLED as i32);
    let at_limit = morph_sep_src(-half, half, -half, half, MorphOp::Dilate);
    assert!(!at_limit.contains("#pragma unroll 4"));
    // (dx_lo, dx_hi, dy_lo, dy_hi): side 66 in x, then in y, then longer.
    for (dx_lo, dx_hi, dy_lo, dy_hi) in [
        (-half - 1, half, 0, 0),
        (0, 0, -half - 1, half),
        (-half - 1, half + 1, -half, half),
        (-512, 512, -512, 512),
        (-MORPH_MAX_OFFSET, MORPH_MAX_OFFSET, 0, 0),
    ] {
        let src = morph_sep_src(dx_lo, dx_hi, dy_lo, dy_hi, MorphOp::Erode);
        let case = format!("dx {dx_lo}..={dx_hi}, dy {dy_lo}..={dy_hi}");
        assert!(src.contains("#pragma unroll 4"), "{case}");
        assert!(src.len() <= at_limit.len(), "{case}: {} bytes", src.len());
    }
}
