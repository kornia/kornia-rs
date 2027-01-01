use super::pyramid_tests::{assert_same_result, bits, reference_build, texture};
use super::*;
use crate::cuda::color::test_utils::{default_stream, separate_context};

fn compare_cuda_pyramid(nvrtc: bool) -> Result<(), Box<dyn std::error::Error>> {
    use kornia_oxide_kernels as oxide;
    let stream = default_stream();
    if !nvrtc && !oxide::IS_STUB && stream.context().compute_capability()? >= oxide::MIN_SM {
        oxide::__private::kernel(&stream, oxide::entry::LK_SCHARR_F32)?;
    }
    for (w, h) in [(1, 1), (1, 17), (23, 1), (2, 2), (641, 479), (1920, 1080)] {
        let mut img = texture(w, h, 0.3, -0.7)?;
        for x in img.as_slice_mut() {
            *x -= 128.0;
        }
        img.as_slice_mut()[0] = -0.0;
        let (levels, dx, dy) = reference_build(&img, 3)?;
        let blank = Image::zeros_cuda(img.size(), &stream)?;
        let mut p = build_lk_pyramid(&blank, 3)?;
        p.compute_gradients()?;
        p.rebuild(&img.to_cuda(&stream)?, 3)?;
        assert!(!p.has_gradients());
        assert_eq!((p.size(), p.num_levels()), (img.size(), 4));
        if nvrtc {
            p.device.as_mut().unwrap().compute_gradients(true)?;
        } else {
            p.compute_gradients()?;
            assert!(p.has_gradients());
        }
        let gradients = &p.device.as_ref().unwrap().gradients;
        assert_eq!(gradients.len(), levels.len());
        for (l, level) in p.levels().iter().enumerate() {
            assert_eq!(level.size(), levels[l].size());
            let (x, y) = &gradients[l];
            let pixels = level.to_host_owned()?;
            let gx = stream.clone_dtoh(x)?;
            let gy = stream.clone_dtoh(y)?;
            stream.synchronize()?;
            let check = |plane, a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len());
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{w}x{h} level {l} {plane}[{i}]");
                }
            };
            check("pixels", levels[l].as_slice(), pixels.as_slice());
            check("dx", dx[l].as_slice(), &gx);
            check("dy", dy[l].as_slice(), &gy);
        }
    }
    Ok(())
}

#[test]
fn lk_scharr_f32_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    compare_cuda_pyramid(false)
}

#[test]
fn lk_scharr_f32_nvrtc_fallback_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    compare_cuda_pyramid(true)
}

/// Each CUDA context needs its own downsampling and fallback functions.
#[test]
fn device_pyramid_separate_contexts() -> Result<(), Box<dyn std::error::Error>> {
    let primary = default_stream();
    let other = separate_context().default_stream();
    let img = texture(31, 25, 0.2, 0.8)?;
    let (levels, dx, _) = reference_build(&img, 2)?;
    let mut p = build_lk_pyramid(&img, 2)?;
    for stream in [&primary, &other, &primary] {
        p.rebuild(&img.to_cuda(stream)?, 2)?;
        let device = p.device.as_mut().unwrap();
        device.compute_gradients(true)?;
        let x = stream.clone_dtoh(&device.gradients[2].0)?;
        stream.synchronize()?;
        assert_eq!(
            p.levels()[2].to_host_owned()?.as_slice(),
            levels[2].as_slice()
        );
        assert_eq!(x, dx[2].as_slice());
    }
    Ok(())
}

/// Managed images and manually supplied managed derivatives remain CPU-readable.
#[test]
fn unified_memory_keeps_host_tracking() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS;

    let stream = default_stream();
    // On devices such as Jetson Orin, a kernel in another test can make CPU
    // access to managed memory unsafe even after this stream is synchronized.
    if stream
        .context()
        .attribute(CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)?
        == 0
    {
        return Ok(());
    }

    let img = texture(48, 40, 0.0, 0.0)?;
    let pts = [[22.0, 22.0]];
    let shared = img.to_cuda_unified(&stream)?;
    for max_level in [0, 2] {
        let params = PyrLKParams {
            max_level,
            ..Default::default()
        };
        let mut pre = build_lk_precomputed(&img, &img, max_level)?;
        let run = |p: &PyrLKPrecomputed| {
            calc_optical_flow_pyr_lk_with_precomputed(p, &pts, None, &params)
        };
        let expected = run(&pre)?;
        assert_eq!(expected.status, [1]);
        pre.grad_y_pyr[max_level] = pre.grad_y_pyr[max_level].to_cuda_unified(&stream)?;
        stream.context().synchronize()?;
        assert_same_result(&expected, &run(&pre)?);
        let result = calc_optical_flow_pyr_lk(&shared, &shared, &pts, None, &params)?;
        assert_same_result(&expected, &result);
    }
    Ok(())
}

/// Rebuilding changes residency. Mixed pairs must never reach a CPU sampler.
#[test]
fn device_pyramid_rebuild_and_tracker_guards() -> Result<(), Box<dyn std::error::Error>> {
    let stream = default_stream();
    let img = texture(32, 24, 0.0, 0.0)?;
    let dev = img.to_cuda(&stream)?;
    let params = PyrLKParams {
        max_level: 2,
        ..Default::default()
    };
    let mut p = build_lk_pyramid(&img, 2)?;
    p.compute_gradients()?;
    let cpu = p.clone();
    p.rebuild(&dev, 2)?;
    p.compute_gradients()?;
    p.compute_gradients()?;
    let clone = p.clone();
    p.rebuild(&Image::zeros_cuda(img.size(), &stream)?, 2)?;
    p.compute_gradients()?;
    assert!(p.levels()[0]
        .to_host_owned()?
        .as_slice()
        .iter()
        .all(|&v| v == 0.0));
    let other = stream.context().new_stream()?;
    p.rebuild(&img.to_cuda(&other)?, 2)?;
    assert!(!p.has_gradients());
    assert_eq!(
        p.levels()[0].0.cuda_stream().unwrap().cu_stream(),
        other.cu_stream()
    );
    assert!(clone.has_gradients());
    assert_eq!(
        clone.levels()[0].to_host_owned()?.as_slice(),
        img.as_slice()
    );
    for (prev, next) in [(&clone, &cpu), (&cpu, &clone)] {
        assert!(matches!(
            calc_optical_flow_pyr_lk_with_pyramids(prev, next, &[], None, &params),
            Err(PyrLKError::Image(ImageError::UnsupportedDevice))
        ));
    }
    assert!(matches!(
        calc_optical_flow_pyr_lk(&img, &dev, &[], None, &params),
        Err(PyrLKError::Image(ImageError::UnsupportedDevice))
    ));
    let mut manual = build_lk_precomputed(&img, &img, 2)?;
    manual.grad_y_pyr[1] = manual.grad_y_pyr[1].to_cuda(&stream)?;
    assert!(matches!(
        calc_optical_flow_pyr_lk_with_precomputed(&manual, &[], None, &params),
        Err(PyrLKError::Image(ImageError::UnsupportedDevice))
    ));
    p.rebuild(&img, 2)?;
    p.compute_gradients()?;
    assert_eq!(bits(p.levels()), bits(cpu.levels()));
    assert_eq!(bits(&p.grad_x), bits(&cpu.grad_x));
    Ok(())
}

/// Reject still permits a fractional tap on the last pixel. When the
/// diagonal neighbor is missing, bilinear_interpolation reuses the top left.
#[test]
fn lk_track_f32_last_column_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    use kornia_oxide_kernels as oxide;
    let s = default_stream();
    if !oxide::IS_STUB && s.context().compute_capability()? >= oxide::MIN_SM {
        oxide::__private::kernel(&s, oxide::entry::LK_TRACK_F32)?;
    }
    let size = ImageSize {
        width: 21,
        height: 21,
    };
    let mut src = Image::<f32, 1>::from_size_val(size, 0.)?;
    src.as_slice_mut()[10 * 21 + 10] = 1.;
    let mut dst = Image::<f32, 1>::from_size_val(size, 0.)?;
    dst.as_slice_mut()[20] = 1.;
    let params = PyrLKParams {
        max_level: 0,
        max_iter: 0,
        border_mode: BorderMode::Reject,
        ..Default::default()
    };
    let pts = [[10.5, 10.5]];
    let cpu = calc_optical_flow_pyr_lk(&src, &dst, &pts, None, &params)?;
    let mut a = build_lk_pyramid(&src.to_cuda(&s)?, 0)?;
    a.compute_gradients()?;
    let b = build_lk_pyramid(&dst.to_cuda(&s)?, 0)?;
    let cuda = calc_optical_flow_pyr_lk_with_pyramids(&a, &b, &pts, None, &params)?;
    assert_eq!(cpu.status, [1]);
    assert_eq!(cpu.error, [2.0 / 441.0]);
    assert_same_result(&cpu, &cuda);
    Ok(())
}

const BORDER_MODES: [BorderMode; 4] = [
    BorderMode::Clamp,
    BorderMode::Mirror,
    BorderMode::Reject,
    BorderMode::Reflect101,
];

// Interior, border, outside and non-finite coordinates for a 127 × 91 image.
const TRACK_POINTS: [[f32; 2]; 9] = [
    [60.75, 42.25],
    [10., 11.125],
    [0.125, 0.375],
    [126.75, 90.125],
    [-2.25, 43.],
    [32., -10.75],
    [99., 75.25],
    [f32::NAN, 0.],
    [f32::INFINITY, 10.],
];

/// CPU SIMD and CUDA sum in different orders. Compare the returned coordinates
/// and mean absolute patch error on normalized images.
#[test]
fn lk_track_f32_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    const POSITION_TOL_PX: f32 = 5e-4;
    const ERROR_TOL: f32 = 5e-6;

    let stream = default_stream();
    let src = texture(127, 91, 0., 0.)?.map(|&v| v / 255.0)?;
    let dst = texture(127, 91, 0.375, -0.625)?.map(|&v| v / 255.0)?;
    let pts = &TRACK_POINTS;
    let mut a = build_lk_pyramid(&src.to_cuda(&stream)?, 3)?;
    a.compute_gradients()?;
    let b = build_lk_pyramid(&dst.to_cuda(&stream)?, 3)?;
    for border_mode in BORDER_MODES {
        let params = PyrLKParams {
            border_mode,
            ..Default::default()
        };
        let cpu = calc_optical_flow_pyr_lk(&src, &dst, pts, None, &params)?;
        let gpu = calc_optical_flow_pyr_lk_with_pyramids(&a, &b, pts, None, &params)?;
        assert_eq!(cpu.status.len(), pts.len());
        assert_eq!(cpu.status, gpu.status, "{border_mode:?}");
        assert_eq!(cpu.status[0], 1);
        for (i, &status) in cpu.status.iter().enumerate() {
            if status == 0 {
                continue;
            }
            for axis in 0..2 {
                let delta = (cpu.next_pts[i][axis] - gpu.next_pts[i][axis]).abs();
                assert!(
                    delta <= POSITION_TOL_PX,
                    "{border_mode:?} point {i} axis {axis}: {delta} px"
                );
            }
            let delta = (cpu.error[i] - gpu.error[i]).abs();
            assert!(
                delta <= ERROR_TOL,
                "{border_mode:?} point {i} error: {delta}"
            );
        }
    }
    Ok(())
}

/// Cover pyramid truncation, two streams, skipped levels and every border policy.
#[test]
fn lk_track_f32_nvrtc_fallback_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    use kornia_oxide_kernels as oxide;
    let stream = default_stream();
    if !oxide::IS_STUB && stream.context().compute_capability()? >= oxide::MIN_SM {
        oxide::__private::kernel(&stream, oxide::entry::LK_TRACK_F32)?;
    }
    let other = stream.context().new_stream()?;
    let pts = TRACK_POINTS;
    let guesses = pts.map(|[x, y]| [x + 0.25, y - 0.5]);
    let src = texture(127, 91, 0., 0.)?;
    let dst = texture(127, 91, 0.375, -0.625)?;
    let mut a = build_lk_pyramid(&src.to_cuda(&stream)?, 4)?;
    let b = build_lk_pyramid(&dst.to_cuda(&other)?, 3)?;
    a.compute_gradients()?;
    for border_mode in BORDER_MODES {
        for (max_iter, use_initial_flow, term_criteria) in [
            (0, true, TermCriteria::Count),
            (3, true, TermCriteria::Eps),
            (30, false, TermCriteria::Both),
        ] {
            let params = PyrLKParams {
                border_mode,
                max_iter,
                use_initial_flow,
                term_criteria,
                ..Default::default()
            };
            let gpu =
                calc_optical_flow_pyr_lk_with_pyramids(&a, &b, &pts, Some(&guesses), &params)?;
            let fallback = device::track(&a, &b, &pts, Some(&guesses), &params, true)?;
            assert_same_result(&gpu, &fallback);
            let cpu = calc_optical_flow_pyr_lk(&src, &dst, &pts, Some(&guesses), &params)?;
            assert_eq!(cpu.status, gpu.status, "{border_mode:?}, {max_iter}");
            assert_eq!(gpu.status[0], 1);
            assert_eq!(&gpu.status[7..], &[0, 0]);
            if max_iter == 0 {
                assert_eq!(gpu.next_pts[0], guesses[0]);
            }
            if max_iter == 30 {
                let [x, y] = gpu.next_pts[0];
                assert!((x - 61.125).hypot(y - 41.625) < 0.1);
            }
        }
    }
    Ok(())
}

/// No stale derivative reuse after a rebuild, even with an empty point list.
#[test]
fn lk_track_f32_guards() -> Result<(), Box<dyn std::error::Error>> {
    let s = default_stream();
    let frame = texture(41, 37, 0., 0.)?.to_cuda(&s)?;
    let mut a = build_lk_pyramid(&frame, 3)?;
    let b = build_lk_pyramid(&frame, 3)?;
    let p = PyrLKParams::default();
    let run = |a, b, params| calc_optical_flow_pyr_lk_with_pyramids(a, b, &[], None, params);
    a.compute_gradients()?;
    assert!(run(&a, &b, &p)?.status.is_empty());
    let bad_window = PyrLKParams {
        win_size: 19,
        ..p.clone()
    };
    assert!(matches!(
        run(&a, &b, &bad_window),
        Err(PyrLKError::InvalidWindowSize(19))
    ));
    let short = build_lk_pyramid(&frame, 2)?;
    assert!(matches!(
        run(&a, &short, &p),
        Err(PyrLKError::InvalidPrecomputedLevels { next_levels: 3, .. })
    ));
    let wrong = build_lk_pyramid(&texture(41, 38, 0., 0.)?.to_cuda(&s)?, 3)?;
    assert!(matches!(
        run(&a, &wrong, &p),
        Err(PyrLKError::InvalidPrecomputedSizes { .. })
    ));
    let different = build_lk_pyramid(
        &texture(41, 37, 0., 0.)?.to_cuda(&separate_context().default_stream())?,
        3,
    )?;
    assert!(matches!(
        run(&a, &different, &p),
        Err(PyrLKError::Image(ImageError::DeviceMismatch))
    ));
    let init = PyrLKParams {
        use_initial_flow: true,
        ..Default::default()
    };
    assert!(matches!(
        run(&a, &b, &init),
        Err(PyrLKError::InitialFlowMissing)
    ));
    assert!(matches!(
        calc_optical_flow_pyr_lk_with_pyramids(&a, &b, &[[0., 0.]], Some(&[]), &init),
        Err(PyrLKError::InitialFlowLengthMismatch { .. })
    ));
    a.rebuild(&frame, 3)?;
    assert!(matches!(
        calc_optical_flow_pyr_lk_with_pyramids(&a, &b, &[], None, &p),
        Err(PyrLKError::InvalidPrecomputedLevels {
            grad_x_levels: 0,
            ..
        })
    ));
    for (w, h) in [(1, 1), (1, 35), (51, 1), (41, 37)] {
        let mut blank = build_lk_pyramid(
            &Image::zeros_cuda(
                ImageSize {
                    width: w,
                    height: h,
                },
                &s,
            )?,
            3,
        )?;
        blank.compute_gradients()?;
        let pts = [[0.25, 0.75]];
        for border_mode in BORDER_MODES {
            let params = PyrLKParams {
                border_mode,
                ..p.clone()
            };
            let out = calc_optical_flow_pyr_lk_with_pyramids(&blank, &blank, &pts, None, &params)?;
            assert_eq!(out.next_pts, pts);
            assert_eq!(out.status, [0]);
            assert_eq!(out.error, [0.]);
        }
    }
    Ok(())
}
