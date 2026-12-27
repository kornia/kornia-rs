use super::*;
use crate::cuda::color::test_utils::default_stream;

fn compare(nvrtc: bool) {
    let stream = default_stream();
    if !nvrtc && !kornia_oxide_kernels::IS_STUB {
        use kornia_oxide_kernels::{__private::kernel, entry};
        kernel(&stream, entry::LK_TRACK_U8).unwrap();
    }
    let other = stream.context().new_stream().unwrap();
    for (w, h, win, level) in [
        (1, 1, 3, 0),
        (1, 31, 9, 1),
        (37, 1, 5, 1),
        (257, 197, 15, 2),
        (641, 479, 31, 3),
        (1920, 1080, 21, 3),
    ] {
        let a = textured(w, h, 0);
        let b = textured(w, h, 3);
        let build = |img: &Image<u8, 1>, grad| LkPyramidU8::new(img, win, level, grad).unwrap();
        let (prev, next) = (build(&a, true), build(&b, false));
        let da = build(&a.to_cuda(&stream).unwrap(), true);
        let db = build(&b.to_cuda(&other).unwrap(), false);
        let mut pts: Vec<_> = (0..127)
            .map(|i| [(i * 173 % w) as f32 + 0.375, (i * 97 % h) as f32 + 0.125])
            .collect();
        pts.extend([
            [0.0, 0.0],
            [-1.5, 1.0],
            [w as f32, h as f32],
            [-100.0, 20.0],
            [f32::NAN, 1.0],
            [f32::from_bits(0x7f801234), 30.0],
            [f32::INFINITY, 4.0],
            [-0.0, f32::from_bits(0xffc01234)],
            // Exact half-ties in the Q14 bilinear weights.
            [10.0 + 1.0 / 128.0, 10.0 + 1.0 / 256.0],
        ]);
        let mut guesses: Vec<_> = pts.iter().map(|p| [p[0] - 2.5, p[1] + 0.25]).collect();
        guesses[0][1] = f32::from_bits(0xff801234);
        for (criteria, iters, initial, cap) in [
            (TermCriteria::Both, 30, false, level),
            (TermCriteria::Count, 4, true, 1),
            (TermCriteria::Eps, 15, true, level),
            (TermCriteria::Eps, 0, true, 0),
        ] {
            let params = PyrLKParams {
                win_size: win,
                max_iter: iters,
                max_level: cap,
                term_criteria: criteria,
                use_initial_flow: initial,
                ..Default::default()
            };
            let guess = initial.then_some(guesses.as_slice());
            let track = |a, b| calc_optical_flow_pyr_lk_u8(a, b, &pts, guess, &params).unwrap();
            let cpu = track(&prev, &next);
            let gpu = if nvrtc {
                device::track(&da.device, &db.device, &pts, guess, &params, true).unwrap()
            } else {
                track(&da, &db)
            };
            assert_eq!(cpu.status, gpu.status);
            for i in 0..pts.len() {
                assert_eq!(
                    cpu.next_pts[i].map(f32::to_bits),
                    gpu.next_pts[i].map(f32::to_bits),
                    "{w}x{h} point {i}"
                );
                assert_eq!(
                    cpu.error[i].to_bits(),
                    gpu.error[i].to_bits(),
                    "{w}x{h} error {i}"
                );
            }
        }
    }
}

#[test]
fn lk_track_u8_bit_exact() {
    compare(false);
}

#[test]
fn lk_track_u8_nvrtc_fallback_bit_exact() {
    compare(true);
}

#[test]
fn device_inputs() {
    let a = textured(64, 64, 0);
    let b = a.to_cuda(&default_stream()).unwrap();
    let build = |img, grad| LkPyramidU8::new(img, 21, 0, grad).unwrap();
    let (host, prev, next) = (build(&a, true), build(&b, true), build(&b, false));
    let params = PyrLKParams::default();
    let run = |p, q| calc_optical_flow_pyr_lk_u8(p, q, &[], None, &params);
    assert!(run(&prev, &next).unwrap().next_pts.is_empty());
    assert!(matches!(
        run(&next, &prev),
        Err(PyrLkU8Error::MissingDerivatives)
    ));
    assert!(run(&host, &next).is_err());
    assert!(run(&prev, &host).is_err());
    let narrow = textured(32, 128, 0).to_cuda(&default_stream()).unwrap();
    let narrow = build(&narrow, false);
    assert!(matches!(
        run(&prev, &narrow),
        Err(PyrLkU8Error::PyramidMismatch { .. })
    ));
    let deeper = LkPyramidU8::new(&b, 21, 1, false).unwrap();
    assert!(matches!(
        run(&prev, &deeper),
        Err(PyrLkU8Error::PyramidMismatch { .. })
    ));
    let wrong = LkPyramidU8::new(&b, 15, 0, false).unwrap();
    assert!(matches!(
        run(&prev, &wrong),
        Err(PyrLkU8Error::PyramidMismatch { .. })
    ));
    let initial = PyrLKParams {
        use_initial_flow: true,
        ..params
    };
    assert!(matches!(
        calc_optical_flow_pyr_lk_u8(&prev, &next, &[[1.0, 2.0]], None, &initial),
        Err(PyrLkU8Error::InitialFlowMissing)
    ));
    assert!(matches!(
        calc_optical_flow_pyr_lk_u8(&prev, &next, &[[1.0, 2.0]], Some(&[]), &initial),
        Err(PyrLkU8Error::InitialFlowLengthMismatch { .. })
    ));
}

#[test]
fn large_window_needs_wide_sums() {
    // Alternating vertical and horizontal edges drive the tensor past i32::MAX.
    let size = ImageSize {
        width: 173,
        height: 163,
    };
    let frame = |shift: usize| {
        let data = (0..size.width * size.height)
            .map(|i| {
                if ((i % size.width + shift) / 3 + i / size.width / 3).is_multiple_of(2) {
                    255u8
                } else {
                    0
                }
            })
            .collect();
        Image::new(size, data).unwrap()
    };
    let (a, b) = (frame(0), frame(1));
    let stream = default_stream();
    let params = PyrLKParams {
        win_size: 129,
        max_level: 0,
        ..Default::default()
    };
    let pts = [[82., 80.], [78.25, 80.75], [0.0, 0.0]];
    let run = |a, b| {
        let prev = LkPyramidU8::new(a, params.win_size, 0, true).unwrap();
        let next = LkPyramidU8::new(b, params.win_size, 0, false).unwrap();
        calc_optical_flow_pyr_lk_u8(&prev, &next, &pts, None, &params).unwrap()
    };
    let cpu = run(&a, &b);
    let (da, db) = (a.to_cuda(&stream).unwrap(), b.to_cuda(&stream).unwrap());
    let gpu = run(&da, &db);
    assert_eq!(cpu.status[0], 1);
    assert_eq!(gpu.status, cpu.status);
    assert_eq!(gpu.next_pts, cpu.next_pts);
    assert_eq!(gpu.error, cpu.error);
}
