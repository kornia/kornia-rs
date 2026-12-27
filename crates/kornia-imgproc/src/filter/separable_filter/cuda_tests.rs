use super::{separable_filter, validate_cuda_shape};
use crate::cuda::color::test_utils::{default_stream, pattern_f32};
use crate::cuda::filter::SEP_FILTER_MAX_BAKED_TAPS;
use kornia_image::{Image, ImageError};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Exercise the signed index and grid limits without large allocations.
#[test]
fn cuda_shape_limits() -> Result<(), ImageError> {
    let max = i32::MAX as usize;
    let rows = crate::depth::cuda_host::MAX_GRID_DIM_Y * crate::cuda::BLOCK_H as usize;
    validate_cuda_shape(max, 1, 1, 1, 1)?;
    assert!(matches!(
        validate_cuda_shape(max + 1, 1, 1, 1, 1),
        Err(ImageError::Cuda(_))
    ));
    validate_cuda_shape(max, rows, 3, 2, 1)?;
    assert!(validate_cuda_shape(max, rows, 3, 3, 1).is_err());
    assert!(validate_cuda_shape(1, rows + 1, 3, 1, 1).is_err());
    assert!(validate_cuda_shape(1, 3, 1, 1, max).is_err());
    assert!(matches!(
        validate_cuda_shape(1, 1, usize::MAX, 1, 1),
        Err(ImageError::UnsupportedChannelCount(_))
    ));
    for (x, y) in [(usize::MAX, 1), (1, usize::MAX)] {
        assert!(matches!(
            validate_cuda_shape(1, 1, 1, x, y),
            Err(ImageError::InvalidKernelLength(..))
        ));
    }
    Ok(())
}

/// Check the public operation across streams against its host path.
fn parity<const C: usize>(w: usize, h: usize, x: &[f32], y: &[f32]) -> TestResult {
    let stream = default_stream();
    let other = stream.context().new_stream()?;
    let mut values = pattern_f32(w * h * C);
    values[0] = -0.0;
    if values.len() > 1 {
        values[1] = f32::NAN;
    }
    let src = Image::<f32, C>::new([w, h].into(), values)?;
    let mut expected = Image::from_size_val(src.size(), 0.0)?;
    separable_filter(&src, &mut expected, x, y)?;

    let device = src.to_cuda(&stream)?;
    let mut dst = Image::zeros_cuda(src.size(), &other)?;
    separable_filter(&device, &mut dst, x, y)?;
    let actual = dst.to_host_owned()?;
    for (i, (&a, &b)) in actual
        .as_slice()
        .iter()
        .zip(expected.as_slice())
        .enumerate()
    {
        if b.is_nan() {
            assert!(a.is_nan(), "expected NaN at {i}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        }
    }
    Ok(())
}

#[test]
fn separable_filter_f32_bit_exact() -> TestResult {
    let taps: Vec<_> = (0..=SEP_FILTER_MAX_BAKED_TAPS)
        .map(|i| (i as f32 - 11.0) / 37.0)
        .collect();
    let baked = &taps[..SEP_FILTER_MAX_BAKED_TAPS as usize];
    // Each axis exercises the 32-tap specialization and the 33-tap runtime loop.
    parity::<1>(39, 37, baked, &taps)?;
    parity::<3>(37, 39, &taps, baked)?;
    parity::<4>(7, 5, &[0.3, -0.7], &[1.0, 0.0, -1.0])?;
    parity::<2>(1, 5, &[f32::NAN, 1.0], &[0.2, -0.1, 0.7])?;
    parity::<3>(5, 1, &[0.25, 0.75], &[f32::NAN, 1.0, f32::NAN])?;
    parity::<1>(1, 1, &[1.0], &[1.0])
}

#[test]
fn unified_and_empty_images() -> TestResult {
    let stream = default_stream();
    let host = Image::<f32, 1>::new([2, 1].into(), vec![1.0, 2.0])?;
    let src = host.to_cuda_unified(&stream)?;
    let mut dst = Image::zeros_cuda_unified(src.size(), &stream)?;
    separable_filter(&src, &mut dst, &[1.0, 2.0], &[1.0])?;
    // Other tests can be running kernels on devices without concurrent managed access.
    let out = dst.to_host_image(&stream)?;
    assert_eq!(out.as_slice(), &[2.0, 5.0]);

    for size in [[0, 3], [3, 0]] {
        let src = Image::<f32, 3>::zeros_cuda(size.into(), &stream)?;
        let mut dst = Image::zeros_cuda(src.size(), &stream)?;
        separable_filter(&src, &mut dst, &[1.0], &[1.0])?;
    }
    Ok(())
}

#[test]
fn rejects_invalid_pairs_and_taps() -> TestResult {
    let stream = default_stream();
    let mut host = Image::<f32, 1>::from_size_val([3, 5].into(), 1.0)?;
    let src = host.to_cuda(&stream)?;
    let mut dst = Image::zeros_cuda(host.size(), &stream)?;
    let mut wrong = Image::zeros_cuda([5, 3].into(), &stream)?;
    let k = &[1.0];
    assert!(matches!(
        separable_filter(&src, &mut wrong, &[], k),
        Err(ImageError::InvalidKernelLength(0, 1))
    ));
    assert!(matches!(
        separable_filter(&src, &mut dst, k, &[]),
        Err(ImageError::InvalidKernelLength(1, 0))
    ));
    assert!(matches!(
        separable_filter(&src, &mut wrong, k, k),
        Err(ImageError::InvalidImageSize(..))
    ));
    assert!(matches!(
        separable_filter(&src, &mut host, k, k),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        separable_filter(&host, &mut dst, k, k),
        Err(ImageError::MixedResidency)
    ));
    let bytes = Image::<u8, 1>::zeros_cuda(host.size(), &stream)?;
    let mut unified = Image::zeros_cuda_unified(host.size(), &stream)?;
    assert!(matches!(
        separable_filter(&bytes, &mut unified, k, k),
        Err(ImageError::UnsupportedDevice)
    ));
    Ok(())
}
