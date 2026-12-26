use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::enhance::adjust_brightness;
use kornia_image::{Image, ImageError};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn input<const C: usize>(w: usize, h: usize) -> Result<Image<f32, C>, ImageError> {
    let values = [
        -0.0,
        0.0,
        1.0,
        -0.25,
        1.25,
        f32::NAN,
        0.25,
        0.75,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        0.1,
    ];
    Image::new(
        [w, h].into(),
        values.into_iter().cycle().take(w * h * C).collect(),
    )
}

fn assert_parity(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "expected NaN at {i}, got {a}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "value {i}: {a} vs {b}");
        }
    }
}

fn check_launcher(stream: &Arc<CudaStream>, fallback: bool) -> TestResult {
    const GUARD: [f32; 8] = [-42.0; 8];
    for (w, h) in [(1, 13), (17, 1), (37, 23), (1920, 1080)] {
        let src = input::<1>(w, h)?;
        let mut expected = Image::from_size_val(src.size(), 0.0)?;
        let n = w * h;
        let x = stream.clone_htod(src.as_slice())?;
        for (factor, clip) in [(-0.0, true), (-0.0, false), (0.25, true), (-0.25, false)] {
            adjust_brightness(&src, &mut expected, factor, clip)?;
            let mut y = stream.clone_htod(&vec![GUARD[0]; n + GUARD.len()])?;
            if fallback {
                launch_with_entry(
                    stream,
                    &x,
                    &mut y,
                    n,
                    factor,
                    clip,
                    Err(oxide::OxideError::Stub),
                )?;
            } else {
                launch_adjust_brightness_f32(stream, &x, &mut y, n, factor, clip)?;
            }
            let actual = stream.clone_dtoh(&y)?;
            stream.synchronize()?;
            assert_parity(&actual[..n], expected.as_slice());
            assert_eq!(actual[n..], GUARD);
        }
    }
    Ok(())
}

#[test]
fn adjust_brightness_f32_bit_exact() -> TestResult {
    let stream = default_stream();
    oxide::__private::kernel(&stream, oxide::entry::ADJUST_BRIGHTNESS_F32)?;
    check_launcher(&stream, false)
}

#[test]
fn adjust_brightness_f32_nvrtc_fallback_bit_exact() -> TestResult {
    check_launcher(&default_stream(), true)
}

#[test]
fn adjust_brightness_f32_invalid_lengths() -> TestResult {
    let stream = default_stream();
    let src = stream.clone_htod(&[1.0f32; 4])?;
    let mut dst = stream.clone_htod(&[2.0f32; 3])?;
    for n in [0, 4, 5, usize::MAX] {
        assert!(launch_adjust_brightness_f32(&stream, &src, &mut dst, n, 0.5, true).is_err());
    }
    let actual = stream.clone_dtoh(&dst)?;
    stream.synchronize()?;
    assert_eq!(actual, [2.0; 3]);
    Ok(())
}

fn check_dispatch<const C: usize>(stream: &Arc<CudaStream>) -> TestResult {
    let src = input::<C>(7, 5)?;
    let mut expected = Image::from_size_val(src.size(), 0.0)?;
    let x = src.to_cuda(stream)?;
    let other = stream.context().new_stream()?;
    let mut y = Image::zeros_cuda(src.size(), &other)?;
    for factor in [-0.25, -0.0, 0.0, 0.25] {
        for clip in [false, true] {
            adjust_brightness(&src, &mut expected, factor, clip)?;
            adjust_brightness(&x, &mut y, factor, clip)?;
            assert_parity(y.to_host_owned()?.as_slice(), expected.as_slice());
        }
    }
    assert!(matches!(
        adjust_brightness(&src, &mut y, 0.0, true),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        adjust_brightness(&x, &mut expected, 0.0, true),
        Err(ImageError::MixedResidency)
    ));
    Ok(())
}

#[test]
fn adjust_brightness_f32_public_dispatch() -> TestResult {
    let stream = default_stream();
    check_dispatch::<1>(&stream)?;
    check_dispatch::<3>(&stream)?;
    check_dispatch::<4>(&stream)?;
    for size in [[0, 4], [4, 0]] {
        let src = Image::<f32, 3>::zeros_cuda(size.into(), &stream)?;
        let mut dst = Image::zeros_cuda(src.size(), &stream)?;
        adjust_brightness(&src, &mut dst, 1.0, true)?;
        let mut wrong = Image::zeros_cuda([1, 1].into(), &stream)?;
        assert!(matches!(
            adjust_brightness(&src, &mut wrong, 0.0, false),
            Err(ImageError::InvalidImageSize(..))
        ));
    }
    let src = Image::<f32, 3>::zeros_cuda([3, 5].into(), &stream)?;
    let mut transposed = Image::zeros_cuda([5, 3].into(), &stream)?;
    assert!(matches!(
        adjust_brightness(&src, &mut transposed, 0.0, false),
        Err(ImageError::InvalidImageSize(..))
    ));
    let src = Image::<f64, 1>::zeros_cuda([2, 1].into(), &stream)?;
    let mut dst = Image::zeros_cuda(src.size(), &stream)?;
    assert!(
        matches!(adjust_brightness(&src, &mut dst, 0.0, false), Err(ImageError::Cuda(msg)) if msg.contains("f32"))
    );
    Ok(())
}
