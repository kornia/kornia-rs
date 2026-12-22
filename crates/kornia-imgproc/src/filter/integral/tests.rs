use crate::filter::{integral_image_f32, integral_image_u8};
use kornia_image::{Image, ImageError, ImageSize};

fn size(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

/// Deterministic pseudo-random bytes. The product is
/// taken in `u64` so it cannot overflow on 32-bit targets.
fn pattern(n: usize) -> Vec<u8> {
    (0..n as u64)
        .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 11) as u8)
        .collect()
}

/// Inclusive integral table of an interleaved `C`-channel image, in `u64`
/// (exact for every size these tests use).
fn reference_u64<const C: usize>(src: &[u8], width: usize, height: usize) -> Vec<u64> {
    let mut table = vec![0u64; width * height * C];
    for y in 0..height {
        for x in 0..width {
            for c in 0..C {
                let i = (y * width + x) * C + c;
                let left = if x > 0 { table[i - C] } else { 0 };
                let up = if y > 0 { table[i - width * C] } else { 0 };
                let diag = if x > 0 && y > 0 {
                    table[i - width * C - C]
                } else {
                    0
                };
                table[i] = u64::from(src[i]) + left + up - diag;
            }
        }
    }
    table
}

fn integral_u8<const C: usize>(width: usize, height: usize, data: Vec<u8>) -> Image<u32, C> {
    let src = Image::<u8, C>::new(size(width, height), data).unwrap();
    let mut dst = Image::<u32, C>::from_size_val(src.size(), 0).unwrap();
    integral_image_u8(&src, &mut dst).unwrap();
    dst
}

/// The table, widened to `u64`, equals the reference exactly.
fn assert_matches_reference<const C: usize>(width: usize, height: usize, data: Vec<u8>) {
    let want = reference_u64::<C>(&data, width, height);
    let got = integral_u8::<C>(width, height, data);
    let got: Vec<u64> = got.as_slice().iter().map(|&v| u64::from(v)).collect();
    assert_eq!(got, want);
}

#[test]
fn test_integral_image_u8_small() {
    let dst = integral_u8::<1>(3, 3, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(dst.as_slice(), &[1, 3, 6, 5, 12, 21, 12, 27, 45]);
}

/// At 1080p the old `f32` table was off by up to 8448 on an all-255 frame.
#[test]
fn test_integral_image_u8_1080p_matches_reference() {
    let (w, h) = (1920, 1080);
    assert_matches_reference::<1>(w, h, vec![255; w * h]);
    assert_matches_reference::<1>(w, h, pattern(w * h));
}

/// The 3×3 box at the bottom-right corner of an all-255 1080p frame sums to
/// 9 · 255.
#[test]
fn test_integral_image_u8_1080p_box_sum() {
    let (w, h) = (1920, 1080);
    let dst = integral_u8::<1>(w, h, vec![255; w * h]);
    let t = |x: usize, y: usize| dst.as_slice()[y * w + x];
    let sum = t(w - 1, h - 1)
        .wrapping_sub(t(w - 4, h - 1))
        .wrapping_sub(t(w - 1, h - 4))
        .wrapping_add(t(w - 4, h - 4));
    assert_eq!(sum, 9 * 255);
}

#[test]
fn test_integral_image_u8_multichannel_matches_reference() {
    let (w, h) = (257, 131);
    assert_matches_reference::<2>(w, h, pattern(w * h * 2));
    assert_matches_reference::<3>(w, h, pattern(w * h * 3));
    assert_matches_reference::<4>(w, h, pattern(w * h * 4));
    // Single row and single column.
    assert_matches_reference::<3>(w, 1, pattern(w * 3));
    assert_matches_reference::<3>(1, h, pattern(h * 3));
}

/// 4200² pixels of 255 sum to 4 498 200 000 > 2^32, so the table wraps. Every
/// entry is the exact sum modulo 2^32, and box sums read with wrapping
/// arithmetic are exact while the box sums to less than 2^32.
#[test]
fn test_integral_image_u8_box_sums_survive_wrapping() {
    let n = 4200usize;
    let dst = integral_u8::<1>(n, n, vec![255; n * n]);
    let table = dst.as_slice();

    let exact = |x: usize, y: usize| 255 * (x as u64 + 1) * (y as u64 + 1);
    assert!(exact(n - 1, n - 1) > u64::from(u32::MAX));
    for y in (0..n).step_by(97).chain([n - 1]) {
        for x in (0..n).step_by(89).chain([n - 1]) {
            assert_eq!(table[y * n + x], exact(x, y) as u32, "entry ({x}, {y})");
        }
    }

    // Box [x0, x1] × [y0, y1], inclusive, with x0, y0 >= 1.
    let t = |x: usize, y: usize| table[y * n + x];
    let box_sum = |x0: usize, y0: usize, x1: usize, y1: usize| {
        t(x1, y1)
            .wrapping_sub(t(x0 - 1, y1))
            .wrapping_sub(t(x1, y0 - 1))
            .wrapping_add(t(x0 - 1, y0 - 1))
    };
    for (x0, y0, x1, y1) in [
        (n - 3, n - 3, n - 1, n - 1),
        (1, 1, 2, 2),
        (2000, 3000, 2063, 3063),
        // 4000 × 4000 · 255 = 4 080 000 000, just below 2^32.
        (100, 150, 4099, 4149),
    ] {
        let want = 255 * ((x1 - x0 + 1) * (y1 - y0 + 1)) as u64;
        assert!(want < 1 << 32);
        assert_eq!(
            u64::from(box_sum(x0, y0, x1, y1)),
            want,
            "box ({x0}, {y0})..=({x1}, {y1})"
        );
    }
}

/// `integral_image_f32` against the `u64` reference, compared in `f32`: the
/// fixtures sum to at most 37 · 23 · 255, far below 2^24, so every entry is an
/// exact `f32`.
fn assert_f32_matches_reference<const C: usize>(width: usize, height: usize) {
    let data = pattern(width * height * C);
    let want: Vec<f32> = reference_u64::<C>(&data, width, height)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let src = Image::<f32, C>::new(
        size(width, height),
        data.iter().map(|&v| f32::from(v)).collect(),
    )
    .unwrap();
    let mut dst = Image::<f32, C>::from_size_val(src.size(), 0.0).unwrap();
    integral_image_f32(&src, &mut dst).unwrap();
    assert_eq!(dst.as_slice(), want.as_slice());
}

#[test]
fn test_integral_image_f32_matches_reference() {
    assert_f32_matches_reference::<1>(37, 23);
    assert_f32_matches_reference::<3>(37, 23);
    assert_f32_matches_reference::<4>(37, 23);
}

#[test]
fn test_integral_image_empty() {
    for (w, h) in [(0, 4), (4, 0), (0, 0)] {
        let src = Image::<u8, 3>::new(size(w, h), vec![]).unwrap();
        let mut dst = Image::<u32, 3>::from_size_val(src.size(), 0).unwrap();
        integral_image_u8(&src, &mut dst).unwrap();

        let src = Image::<f32, 3>::new(size(w, h), vec![]).unwrap();
        let mut dst = Image::<f32, 3>::from_size_val(src.size(), 0.0).unwrap();
        integral_image_f32(&src, &mut dst).unwrap();
    }
}

/// A destination with the same pixel count but another shape is rejected and
/// left untouched.
#[test]
fn test_integral_image_size_mismatch() {
    let src = Image::<u8, 1>::new(size(4, 6), pattern(24)).unwrap();
    let mut dst = Image::<u32, 1>::from_size_val(size(6, 4), 7).unwrap();
    let err = integral_image_u8(&src, &mut dst).unwrap_err();
    assert!(
        matches!(err, ImageError::InvalidImageSize(4, 6, 6, 4)),
        "{err:?}"
    );
    assert!(dst.as_slice().iter().all(|&v| v == 7));

    let src = Image::<f32, 1>::from_size_val(size(4, 6), 1.0).unwrap();
    let mut dst = Image::<f32, 1>::from_size_val(size(6, 4), 7.0).unwrap();
    let err = integral_image_f32(&src, &mut dst).unwrap_err();
    assert!(
        matches!(err, ImageError::InvalidImageSize(4, 6, 6, 4)),
        "{err:?}"
    );
    assert!(dst.as_slice().iter().all(|&v| v == 7.0));
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::cuda::color::test_utils::default_stream as stream;
    use crate::cuda::filter::{launch_integral_image_cuda, launch_integral_image_u8_cuda};
    use cudarc::driver::{CudaStream, DeviceRepr, ValidAsZeroBits};
    use std::sync::Arc;

    /// A device image of `size` filled with `val`.
    fn device_filled<T, const C: usize>(
        size: ImageSize,
        val: T,
        stream: &Arc<CudaStream>,
    ) -> Image<T, C>
    where
        T: DeviceRepr + ValidAsZeroBits + Clone + Default + 'static,
    {
        Image::<T, C>::from_size_val(size, val)
            .unwrap()
            .to_cuda(stream)
            .unwrap()
    }

    /// The device table of `data` equals the CPU table, through both the
    /// residency dispatch and the launcher.
    fn assert_device_matches_cpu<const C: usize>(width: usize, height: usize, data: Vec<u8>) {
        let stream = stream();
        let src = Image::<u8, C>::new(size(width, height), data).unwrap();
        let mut cpu = Image::<u32, C>::from_size_val(src.size(), 0).unwrap();
        integral_image_u8(&src, &mut cpu).unwrap();

        let src_dev = src.to_cuda(&stream).unwrap();
        for launcher in [true, false] {
            // Pre-fill so a skipped write cannot match by accident.
            let mut dst_dev = device_filled::<u32, C>(src.size(), 7, &stream);
            if launcher {
                launch_integral_image_u8_cuda(&src_dev, &mut dst_dev, &stream).unwrap();
            } else {
                integral_image_u8(&src_dev, &mut dst_dev).unwrap();
            }
            stream.synchronize().unwrap();
            assert!(
                dst_dev.to_host(&stream).unwrap().as_slice() == cpu.as_slice(),
                "launcher={launcher} C={C} {width}x{height}"
            );
        }
    }

    #[test]
    fn test_integral_image_u8_cuda_matches_cpu() {
        assert_device_matches_cpu::<1>(3, 3, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_device_matches_cpu::<1>(1920, 1080, vec![255; 1920 * 1080]);
        assert_device_matches_cpu::<1>(1920, 1080, pattern(1920 * 1080));
        assert_device_matches_cpu::<3>(641, 359, pattern(641 * 359 * 3));
        assert_device_matches_cpu::<2>(129, 61, pattern(129 * 61 * 2));
        assert_device_matches_cpu::<4>(97, 53, pattern(97 * 53 * 4));
        assert_device_matches_cpu::<3>(1, 300, pattern(300 * 3));
        assert_device_matches_cpu::<3>(300, 1, pattern(300 * 3));
    }

    /// 4200² · 255 passes 2^32: the device wraps exactly as the CPU does.
    #[test]
    fn test_integral_image_u8_cuda_wraps() {
        assert_device_matches_cpu::<1>(4200, 4200, vec![255; 4200 * 4200]);
        assert_device_matches_cpu::<3>(4200, 4200, vec![255; 4200 * 4200 * 3]);
    }

    /// The launcher rejects host images, also empty ones.
    #[test]
    fn test_integral_image_u8_cuda_rejects_host_images() {
        let stream = stream();
        for (w, h) in [(0, 4), (3, 2)] {
            let src = Image::<u8, 1>::new(size(w, h), pattern(w * h)).unwrap();
            let mut dst = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();
            let err = launch_integral_image_u8_cuda(&src, &mut dst, &stream).unwrap_err();
            assert!(matches!(err, ImageError::Cuda(_)), "{w}x{h}: {err:?}");
        }
    }

    #[test]
    fn test_integral_image_u8_cuda_empty_and_mismatch() {
        let stream = stream();
        for (w, h) in [(0, 4), (4, 0)] {
            let src = Image::<u8, 1>::new(size(w, h), vec![]).unwrap();
            let src_dev = src.to_cuda(&stream).unwrap();
            let mut dst_dev = device_filled::<u32, 1>(src.size(), 0, &stream);
            launch_integral_image_u8_cuda(&src_dev, &mut dst_dev, &stream).unwrap();
            integral_image_u8(&src_dev, &mut dst_dev).unwrap();
        }

        let src_dev = Image::<u8, 1>::new(size(4, 6), pattern(24))
            .unwrap()
            .to_cuda(&stream)
            .unwrap();
        let mut dst_dev = device_filled::<u32, 1>(size(6, 4), 7, &stream);
        let err = launch_integral_image_u8_cuda(&src_dev, &mut dst_dev, &stream).unwrap_err();
        assert!(
            matches!(err, ImageError::InvalidImageSize(4, 6, 6, 4)),
            "{err:?}"
        );
        let err = integral_image_u8(&src_dev, &mut dst_dev).unwrap_err();
        assert!(
            matches!(err, ImageError::InvalidImageSize(4, 6, 6, 4)),
            "{err:?}"
        );
        stream.synchronize().unwrap();
        let host = dst_dev.to_host(&stream).unwrap();
        assert!(host.as_slice().iter().all(|&v| v == 7));
    }

    /// The `f32` device path is bit-exact with the CPU table: both add in the
    /// same order, also for fractional inputs.
    #[test]
    fn test_integral_image_f32_cuda_matches_cpu() {
        fn check<const C: usize>(width: usize, height: usize) {
            let stream = stream();
            let data = pattern(width * height * C)
                .into_iter()
                .map(|v| f32::from(v) / 255.0)
                .collect();
            let src = Image::<f32, C>::new(size(width, height), data).unwrap();
            let mut cpu = Image::<f32, C>::from_size_val(src.size(), 0.0).unwrap();
            integral_image_f32(&src, &mut cpu).unwrap();

            let src_dev = src.to_cuda(&stream).unwrap();
            for launcher in [true, false] {
                let mut dst_dev = device_filled::<f32, C>(src.size(), 0.0, &stream);
                if launcher {
                    launch_integral_image_cuda(&src_dev, &mut dst_dev, &stream).unwrap();
                } else {
                    integral_image_f32(&src_dev, &mut dst_dev).unwrap();
                }
                stream.synchronize().unwrap();
                let got = dst_dev.to_host(&stream).unwrap();
                assert!(
                    got.as_slice() == cpu.as_slice(),
                    "launcher={launcher} C={C}"
                );
            }
        }
        check::<1>(333, 77);
        check::<2>(333, 77);
        check::<3>(333, 77);
        check::<4>(333, 77);
    }

    /// The launcher rejects host images, also empty ones.
    #[test]
    fn test_integral_image_f32_cuda_rejects_host_images() {
        let stream = stream();
        for (w, h) in [(0, 4), (3, 2)] {
            let src = Image::<f32, 1>::from_size_val(size(w, h), 1.0).unwrap();
            let mut dst = Image::<f32, 1>::from_size_val(src.size(), 0.0).unwrap();
            let err = launch_integral_image_cuda(&src, &mut dst, &stream).unwrap_err();
            assert!(matches!(err, ImageError::Cuda(_)), "{w}x{h}: {err:?}");
        }
    }

    #[test]
    fn test_integral_image_f32_cuda_empty() {
        let stream = stream();
        for (w, h) in [(0, 4), (4, 0), (0, 0)] {
            let src_dev = device_filled::<f32, 3>(size(w, h), 0.0, &stream);
            let mut dst_dev = device_filled::<f32, 3>(size(w, h), 0.0, &stream);
            launch_integral_image_cuda(&src_dev, &mut dst_dev, &stream).unwrap();
            integral_image_f32(&src_dev, &mut dst_dev).unwrap();
        }
    }

    /// The launcher checks sizes itself. The images have equal pixel counts, so
    /// a missing check fails the test without writing out of bounds.
    #[test]
    fn test_integral_image_f32_cuda_size_mismatch() {
        let stream = stream();
        let src_dev = device_filled::<f32, 1>(size(4, 6), 1.0, &stream);
        let mut dst_dev = device_filled::<f32, 1>(size(6, 4), 7.0, &stream);
        let err = launch_integral_image_cuda(&src_dev, &mut dst_dev, &stream).unwrap_err();
        assert!(
            matches!(err, ImageError::InvalidImageSize(4, 6, 6, 4)),
            "{err:?}"
        );
        stream.synchronize().unwrap();
        let host = dst_dev.to_host(&stream).unwrap();
        assert!(host.as_slice().iter().all(|&v| v == 7.0));
    }
}
