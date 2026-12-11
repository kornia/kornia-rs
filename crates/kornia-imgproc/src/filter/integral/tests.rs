use crate::filter::integral_image_u8;
use kornia_image::{Image, ImageSize};

/// Asserts `got == want` element-wise, reporting the first mismatch.
fn assert_table_eq(got: &[u32], want: &[u64]) {
    assert_eq!(got.len(), want.len());
    if let Some(i) = got.iter().zip(want).position(|(&a, &b)| a as u64 != b) {
        panic!("table[{i}] = {}, want {}", got[i], want[i]);
    }
}

#[test]
fn test_integral_image_u8() {
    let src = Image::<u8, 1>::new(
        ImageSize {
            width: 3,
            height: 3,
        },
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
    )
    .unwrap();
    let mut dst = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();

    integral_image_u8(&src, &mut dst).unwrap();

    assert_eq!(dst.as_slice(), &[1, 3, 6, 5, 12, 21, 12, 27, 45]);
}

/// Exact `u64` summed-area table, the reference for the tests below.
fn integral_u64(data: &[u8], w: usize, h: usize, c: usize) -> Vec<u64> {
    let mut ii = vec![0u64; w * h * c];
    for y in 0..h {
        for ch in 0..c {
            let mut row = 0u64;
            for x in 0..w {
                let i = (y * w + x) * c + ch;
                row += data[i] as u64;
                ii[i] = row + if y > 0 { ii[i - w * c] } else { 0 };
            }
        }
    }
    ii
}

fn pattern(n: usize) -> Vec<u8> {
    // u64: the product overflows a 32-bit usize.
    (0..n as u64)
        .map(|i| ((i * 2654435761) >> 7) as u8)
        .collect()
}

/// An f32 table (the old output) of an all-255 1080p frame was off by up to
/// 8448, and a 3x3 box sum read from it by up to 87. The u32 table is exact.
#[test]
fn test_integral_image_u8_exact_at_1080p() {
    let (w, h) = (1920usize, 1080usize);
    for data in [vec![255u8; w * h], pattern(w * h)] {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: w,
                height: h,
            },
            data.clone(),
        )
        .unwrap();
        let mut dst = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();
        integral_image_u8(&src, &mut dst).unwrap();
        let want = integral_u64(&data, w, h, 1);
        assert_table_eq(dst.as_slice(), &want);
    }
}

/// Channels are summed independently.
#[test]
fn test_integral_image_u8_c3() {
    let (w, h) = (37usize, 23usize);
    let data = pattern(w * h * 3);
    let src = Image::<u8, 3>::new(
        ImageSize {
            width: w,
            height: h,
        },
        data.clone(),
    )
    .unwrap();
    let mut dst = Image::<u32, 3>::from_size_val(src.size(), 0).unwrap();
    integral_image_u8(&src, &mut dst).unwrap();
    let want = integral_u64(&data, w, h, 3);
    assert_table_eq(dst.as_slice(), &want);
}

/// Past 2^32 the table wraps, and a box sum taken with wrapping arithmetic is
/// still exact (the documented contract).
#[test]
fn test_integral_image_u8_box_sums_survive_wrapping() {
    let (w, h) = (4200usize, 4200usize); // 255 * 4200^2 > 2^32
    let src = Image::<u8, 1>::new(
        ImageSize {
            width: w,
            height: h,
        },
        vec![255; w * h],
    )
    .unwrap();
    let mut dst = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();
    integral_image_u8(&src, &mut dst).unwrap();
    let t = dst.as_slice();
    let at = |x: usize, y: usize| t[y * w + x];
    // 3x3 box (x, y) in [w-3, w) x [h-3, h).
    let box3 = at(w - 1, h - 1)
        .wrapping_sub(at(w - 4, h - 1))
        .wrapping_sub(at(w - 1, h - 4))
        .wrapping_add(at(w - 4, h - 4));
    assert_eq!(box3, 9 * 255);
    assert_eq!(
        at(w - 1, h - 1) as u64,
        (255u64 * (w * h) as u64) % (1u64 << 32)
    );
}

/// `integral_image_f32` (the shared two-pass helper) is exact on integer
/// inputs below 2^24, for 1, 3 and 4 channels.
#[test]
fn test_integral_image_f32_channels() {
    fn check<const C: usize>(w: usize, h: usize) {
        let data = pattern(w * h * C);
        let src = Image::<f32, C>::new(
            ImageSize {
                width: w,
                height: h,
            },
            data.iter().map(|&v| v as f32).collect(),
        )
        .unwrap();
        let mut dst = Image::<f32, C>::from_size_val(src.size(), 0.0).unwrap();
        crate::filter::integral_image_f32(&src, &mut dst).unwrap();
        // The sums stay below 2^24, so each is exact in f32.
        let want: Vec<f32> = integral_u64(&data, w, h, C)
            .iter()
            .map(|&v| v as f32)
            .collect();
        assert_eq!(dst.as_slice(), want.as_slice(), "{w}x{h}x{C}");
    }
    check::<1>(37, 23);
    check::<3>(37, 23);
    check::<4>(37, 23);
}

/// Same pixel count, different shape: rejected, `dst` untouched.
#[test]
fn test_integral_image_u8_size_mismatch() {
    let src = Image::<u8, 1>::from_size_val(
        ImageSize {
            width: 4,
            height: 6,
        },
        1,
    )
    .unwrap();
    let mut dst = Image::<u32, 1>::from_size_val(
        ImageSize {
            width: 6,
            height: 4,
        },
        7,
    )
    .unwrap();
    assert!(integral_image_u8(&src, &mut dst).is_err());
    assert!(dst.as_slice().iter().all(|&v| v == 7));
}

/// Empty images are a no-op (a zero-width image used to panic).
#[test]
fn test_integral_image_empty() {
    for (width, height) in [(0, 4), (4, 0), (0, 0)] {
        let size = ImageSize { width, height };
        let src = Image::<u8, 3>::new(size, vec![]).unwrap();
        let mut dst = Image::<u32, 3>::new(size, vec![]).unwrap();
        integral_image_u8(&src, &mut dst).unwrap();
        let src = Image::<f32, 3>::new(size, vec![]).unwrap();
        let mut dst = Image::<f32, 3>::new(size, vec![]).unwrap();
        crate::filter::integral_image_f32(&src, &mut dst).unwrap();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_integral_image_cuda() {
    use cudarc::driver::CudaContext;

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();

    fn check<const C: usize>(
        w: usize,
        h: usize,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    ) {
        let src = Image::<u8, C>::new(
            ImageSize {
                width: w,
                height: h,
            },
            pattern(w * h * C),
        )
        .unwrap();
        let mut cpu = Image::<u32, C>::from_size_val(src.size(), 0).unwrap();
        integral_image_u8(&src, &mut cpu).unwrap();
        let src_dev = src.to_cuda(stream).unwrap();
        let mut dst_dev = Image::<u32, C>::zeros_cuda(src.size(), stream).unwrap();
        integral_image_u8(&src_dev, &mut dst_dev).unwrap();
        stream.synchronize().unwrap();
        let dev = dst_dev.to_host_owned().unwrap();
        assert_eq!(dev.as_slice(), cpu.as_slice(), "{w}x{h}x{C}");
    }
    check::<1>(3, 3, &stream);
    check::<1>(1920, 1080, &stream);
    check::<3>(67, 43, &stream);
    check::<4>(33, 17, &stream);
}

/// The device table wraps past 2^32 exactly like the CPU one.
#[cfg(feature = "cuda")]
#[test]
fn test_integral_image_cuda_wraps() {
    use cudarc::driver::CudaContext;

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let (w, h) = (4200usize, 4200usize); // 255 * 4200^2 > 2^32
    let src = Image::<u8, 1>::new(
        ImageSize {
            width: w,
            height: h,
        },
        vec![255; w * h],
    )
    .unwrap();
    let mut cpu = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();
    integral_image_u8(&src, &mut cpu).unwrap();
    let src_dev = src.to_cuda(&stream).unwrap();
    let mut dst_dev = Image::<u32, 1>::zeros_cuda(src.size(), &stream).unwrap();
    integral_image_u8(&src_dev, &mut dst_dev).unwrap();
    stream.synchronize().unwrap();
    let dev = dst_dev.to_host_owned().unwrap();
    assert_eq!(
        dev.as_slice()[w * h - 1] as u64,
        (255u64 * (w * h) as u64) % (1u64 << 32)
    );
    assert!(dev.as_slice() == cpu.as_slice());
}

/// `launch_integral_image_cuda` (f32 table) matches the CPU f32 table for u8
/// and f32 input, below 2^24 where f32 sums are exact.
#[cfg(feature = "cuda")]
#[test]
fn test_integral_image_cuda_f32_table() {
    use crate::filter::integral::cuda::integral_image_cuda;
    use crate::filter::integral_image_f32;
    use cudarc::driver::CudaContext;

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let size = ImageSize {
        width: 67,
        height: 43,
    };
    let data = pattern(size.width * size.height * 3);
    let src_f32 = Image::<f32, 3>::new(size, data.iter().map(|&v| v as f32).collect()).unwrap();
    let src_u8 = Image::<u8, 3>::new(size, data).unwrap();
    let mut cpu = Image::<f32, 3>::from_size_val(size, 0.0).unwrap();
    integral_image_f32(&src_f32, &mut cpu).unwrap();

    let mut dst_dev = Image::<f32, 3>::zeros_cuda(size, &stream).unwrap();
    integral_image_cuda(&src_u8.to_cuda(&stream).unwrap(), &mut dst_dev, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        dst_dev.to_host_owned().unwrap().as_slice(),
        cpu.as_slice(),
        "u8 input"
    );

    let mut dst_dev = Image::<f32, 3>::zeros_cuda(size, &stream).unwrap();
    integral_image_cuda(&src_f32.to_cuda(&stream).unwrap(), &mut dst_dev, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        dst_dev.to_host_owned().unwrap().as_slice(),
        cpu.as_slice(),
        "f32 input"
    );
}
