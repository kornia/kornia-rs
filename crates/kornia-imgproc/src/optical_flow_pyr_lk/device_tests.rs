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

/// Device preparation is supported, but every f32 tracker is host-only.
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
    for (prev, next) in [(&clone, &cpu), (&cpu, &clone), (&clone, &p)] {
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
