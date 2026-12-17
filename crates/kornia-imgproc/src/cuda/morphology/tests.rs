use super::{
    check_offsets, is_full_box, launch_morphology_u8_cuda, MorphBorder, MorphOp, MORPH_MAX_OFFSET,
};
use crate::cuda::color::test_utils::{default_stream, pattern_u8};
use cudarc::driver::{CudaContext, CudaStream};
use std::sync::Arc;

/// Dilates a one-channel image on the device with replicate borders and
/// compares it with a host fold over the same taps.
fn assert_dilate_matches_host(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    (w, h): (usize, usize),
    taps: &[i32],
) {
    let src = pattern_u8(w * h);
    let d_src = stream.clone_htod(&src).unwrap();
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
        MorphOp::Dilate,
        MorphBorder::Replicate,
        None,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let clamp = |v: i64, len: usize| v.clamp(0, len as i64 - 1) as usize;
    let mut expected = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            for tap in taps.chunks_exact(2) {
                let sy = clamp(y as i64 + i64::from(tap[0]), h);
                let sx = clamp(x as i64 + i64::from(tap[1]), w);
                expected[y * w + x] = expected[y * w + x].max(src[sy * w + sx]);
            }
        }
    }
    let got = stream.clone_dtoh(&d_dst).unwrap();
    let mismatch = got.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(mismatch, None, "first wrong pixel index, {w}x{h}");
}

/// With every `dx` negative, the last word of a row is readable but must
/// not be stored as a word: it would spill into the next row. The image is
/// wide so that a row's end runs in a later block than the next row's
/// start; on a narrow image the owning thread overwrites the spill.
#[test]
fn shifted_box_row_pass_stays_in_its_row() {
    let stream = default_stream();
    let taps: Vec<i32> = (-7..=-3).flat_map(|dx| [0, dx]).collect();
    assert_dilate_matches_host(stream.context(), &stream, (65537, 64), &taps);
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
        assert_dilate_matches_host(&ctx, &stream, (32, 16), &row);
        assert_dilate_matches_host(&ctx, &stream, (32, 16), &column);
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
