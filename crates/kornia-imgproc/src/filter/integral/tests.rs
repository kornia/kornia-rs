use crate::filter::integral_image_u8;
use kornia_image::{Image, ImageSize};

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
    (0..n).map(|i| ((i * 2654435761usize) >> 7) as u8).collect()
}

/// An f32 table (the old output) was off by up to 8448 at 1080p, and a 3x3
/// box sum read from it by 33. The u32 table is exact.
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
        assert!(dst
            .as_slice()
            .iter()
            .zip(&want)
            .all(|(&a, &b)| a as u64 == b));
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
    assert!(dst
        .as_slice()
        .iter()
        .zip(&want)
        .all(|(&a, &b)| a as u64 == b));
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
