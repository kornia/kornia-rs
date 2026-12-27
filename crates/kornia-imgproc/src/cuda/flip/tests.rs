use std::mem::ManuallyDrop;

use cudarc::driver::DevicePtr;
use kornia_image::ImageSize;

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::flip::horizontal_flip;

const SENTINEL: u8 = 0xA5;

/// An image that shows a pixel read from the wrong place: with 3 and 4 channels
/// all pixels differ, with 1 channel equal pixels are unevenly spaced.
fn test_image<const C: usize>(width: usize, height: usize) -> Image<u8, C> {
    let data = (0..(width * height) as u32)
        .flat_map(|i| {
            let hash = i.wrapping_mul(0x9E37_79B1);
            // The low byte of `hash` repeats every 256 pixels.
            let pixel = if C == 1 { hash >> 24 } else { hash };
            pixel.to_le_bytes().into_iter().take(C)
        })
        .collect();
    Image::new(ImageSize { width, height }, data).unwrap()
}

fn cpu_flip<const C: usize>(src: &Image<u8, C>) -> Vec<u8> {
    let mut dst = Image::<u8, C>::from_size_val(src.size(), 0).unwrap();
    horizontal_flip(src, &mut dst).unwrap();
    dst.as_slice().to_vec()
}

/// Launch on slices that start `src_off` and `dst_off` bytes into their buffers
/// and compare with the CPU path; no byte around `dst` may change.
fn check_launch<const C: usize>(
    (width, height): (usize, usize),
    (src_off, dst_off): (usize, usize),
    which: FlipKernel,
) {
    const PAD: usize = 16;
    let stream = default_stream();
    let src = test_image::<C>(width, height);
    let n = width * height * C;
    let padded = [&vec![0; src_off], src.as_slice()].concat();
    let d_src = stream.clone_htod(&padded).unwrap();
    let d_dst = stream
        .clone_htod(&vec![SENTINEL; dst_off + n + PAD])
        .unwrap();
    let alias = |buffer: &CudaSlice<u8>, offset: usize| {
        let ptr = buffer.device_ptr(&stream).0 + offset as u64;
        // SAFETY: `ptr..ptr + n` is inside `buffer`, which outlives the alias, and
        // `ManuallyDrop` keeps the alias from freeing it.
        ManuallyDrop::new(unsafe { stream.upgrade_device_ptr::<u8>(ptr, n) })
    };
    let (a_src, mut a_dst) = (alias(&d_src, src_off), alias(&d_dst, dst_off));
    let dims = (width as u32, height as u32);
    launch_horizontal_flip_u8(&stream, &a_src, &mut a_dst, dims, C, which).unwrap();

    let out = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let (before, rest) = out.split_at(dst_off);
    let (image, after) = rest.split_at(n);
    let what = format!("{width}x{height}x{C}, offsets {src_off} and {dst_off}");
    // Not `assert_eq!`, which would print whole images.
    assert!(image == cpu_flip(&src), "GPU != CPU: {what}");
    assert!(
        before.iter().chain(after).all(|&b| b == SENTINEL),
        "wrote outside dst: {what}"
    );
}

/// Every width up to 300 (all remainders of the 4 pixels a thread writes and of
/// the 128 pixels a block spans), one column, one row, many blocks and HD.
fn check_sizes<const C: usize>(which: FlipKernel) {
    for width in 1..=300 {
        check_launch::<C>((width, 3), (0, 0), which);
    }
    for size in [(1, 1031), (4099, 1), (641, 479), (1920, 1080)] {
        check_launch::<C>(size, (0, 0), which);
    }
}

/// The launcher at all sizes, and the public function on device images.
fn check_bit_exact<const C: usize>() {
    check_sizes::<C>(FlipKernel::Auto);
    let stream = default_stream();
    for (width, height) in [(1, 1), (127, 9), (1920, 1080)] {
        let src = test_image::<C>(width, height);
        let mut dst = Image::zeros_cuda(src.size(), &stream).unwrap();
        horizontal_flip(&src.to_cuda(&stream).unwrap(), &mut dst).unwrap();
        let out = dst.to_host_owned().unwrap();
        assert!(out.as_slice() == cpu_flip(&src), "{width}x{height}x{C}");
    }
}

#[test]
fn horizontal_flip_u8_c1_bit_exact() {
    check_bit_exact::<1>();
}

#[test]
fn horizontal_flip_u8_c3_bit_exact() {
    check_bit_exact::<3>();
}

#[test]
fn horizontal_flip_u8_c4_bit_exact() {
    check_bit_exact::<4>();
}

#[test]
fn horizontal_flip_u8_c1_nvrtc_fallback_bit_exact() {
    check_sizes::<1>(FlipKernel::Nvrtc);
}

#[test]
fn horizontal_flip_u8_c3_nvrtc_fallback_bit_exact() {
    check_sizes::<3>(FlipKernel::Nvrtc);
}

#[test]
fn horizontal_flip_u8_c4_nvrtc_fallback_bit_exact() {
    check_sizes::<4>(FlipKernel::Nvrtc);
}

/// Slices at every offset from a word (a DLPack view can start at any byte), at
/// widths that would otherwise take the word path and at others.
#[test]
fn horizontal_flip_u8_misaligned() {
    fn check<const C: usize>() {
        for src_off in 0..4 {
            for dst_off in 0..4 {
                for width in [4, 7, 128, 300] {
                    check_launch::<C>((width, 3), (src_off, dst_off), FlipKernel::Auto);
                }
            }
        }
    }
    check::<1>();
    check::<3>();
    check::<4>();
}

/// The tallest image for blocks of `BLOCK_ROWS`, one row more, and the tallest
/// that the launcher accepts.
#[test]
fn horizontal_flip_u8_tall_images() {
    for height in [65_535 * 4, 65_535 * 4 + 1, 65_535 * 32] {
        check_launch::<1>((3, height), (0, 0), FlipKernel::Auto);
        check_launch::<4>((1, height), (0, 0), FlipKernel::Nvrtc);
    }
}

/// `Auto` picks the cuda-oxide kernel wherever it can load; otherwise the parity
/// tests above would pass without it.
#[test]
fn horizontal_flip_u8_kernel_selection() {
    let stream = default_stream();
    let sm = stream.context().compute_capability().unwrap();
    let auto_px = if oxide::IS_STUB || sm < oxide::MIN_SM {
        1
    } else {
        4
    };
    for index in 0..ENTRIES.len() {
        let px = |which| horizontal_flip_u8_kernel(&stream, index, which).unwrap().1;
        assert_eq!(px(FlipKernel::Auto), auto_px);
        assert_eq!(px(FlipKernel::Nvrtc), 1);
    }
}

/// What the launcher rejects, by the message of the check that must fire, and
/// its no-ops; none of them writes.
#[test]
fn horizontal_flip_u8_launcher_checks() {
    let stream = default_stream();
    let mut bytes_12 = stream.clone_htod(&[SENTINEL; 12]).unwrap();
    let mut bytes_11 = stream.clone_htod(&[SENTINEL; 11]).unwrap();
    let auto = FlipKernel::Auto;
    let max_width = i32::MAX as u32;
    for (dims, channels, message) in [
        ((4, 1), 3, "a buffer is shorter than 4x1x3"),
        ((max_width, 65_535 * 32), 4, "a buffer is shorter than"),
        ((max_width + 1, 1), 1, "is too large"),
        ((1, 65_535 * 32 + 1), 1, "is too large"),
        ((2, 1), 2, "Unsupported channel count 2"),
        ((0, 1), 2, "Unsupported channel count 2"),
    ] {
        let short_dst =
            launch_horizontal_flip_u8(&stream, &bytes_12, &mut bytes_11, dims, channels, auto);
        let short_src =
            launch_horizontal_flip_u8(&stream, &bytes_11, &mut bytes_12, dims, channels, auto);
        for result in [short_dst, short_src] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(message), "{dims:?}x{channels}: {error}");
        }
    }
    for dims in [(0, 5), (5, 0), (0, 0)] {
        launch_horizontal_flip_u8(&stream, &bytes_12, &mut bytes_11, dims, 3, auto).unwrap();
    }
    for buffer in [&bytes_12, &bytes_11] {
        let bytes = stream.clone_dtoh(buffer).unwrap();
        stream.synchronize().unwrap();
        assert!(bytes.iter().all(|&b| b == SENTINEL));
    }
}

type Alloc<T, const C: usize> = fn(ImageSize, &Arc<CudaStream>) -> Result<Image<T, C>, ImageError>;

fn flip_new<T, const C: usize>(alloc: Alloc<T, C>, size: [usize; 2]) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + 'static,
{
    let stream = default_stream();
    let mut dst = alloc(size.into(), &stream)?;
    horizontal_flip(&alloc(size.into(), &stream)?, &mut dst)
}

/// Images without a GPU kernel and bad pairs return a typed error, in device and
/// in unified memory; empty images are a no-op.
#[test]
fn horizontal_flip_device_errors_and_empty_images() {
    let stream = default_stream();
    for alloc in [
        Image::zeros_cuda as Alloc<f32, 3>,
        Image::zeros_cuda_unified,
    ] {
        let mut host = Image::from_size_val([4, 2].into(), 0.0).unwrap();
        let mut image = alloc(host.size(), &stream).unwrap();
        // Also when paired with a host image: the pixel type is checked first.
        for result in [
            flip_new(alloc, [4, 2]),
            horizontal_flip(&image, &mut host),
            horizontal_flip(&host, &mut image),
        ] {
            assert!(matches!(result, Err(ImageError::UnsupportedDevice)));
        }
    }
    for alloc in [Image::zeros_cuda as Alloc<u8, 2>, Image::zeros_cuda_unified] {
        for size in [[4, 2], [0, 5]] {
            let result = flip_new(alloc, size);
            assert!(matches!(
                result,
                Err(ImageError::UnsupportedChannelCount(2))
            ));
        }
    }
    for alloc in [Image::zeros_cuda as Alloc<u8, 3>, Image::zeros_cuda_unified] {
        let mut host = test_image::<3>(4, 2);
        let mut image = alloc([4, 2].into(), &stream).unwrap();
        let mut turned = alloc([2, 4].into(), &stream).unwrap();
        let to_host = horizontal_flip(&image, &mut host);
        assert!(matches!(to_host, Err(ImageError::MixedResidency)));
        let from_host = horizontal_flip(&host, &mut image);
        assert!(matches!(from_host, Err(ImageError::MixedResidency)));
        let other_size = horizontal_flip(&image, &mut turned);
        assert!(matches!(
            other_size,
            Err(ImageError::InvalidImageSize(4, 2, 2, 4))
        ));
        for size in [[0, 0], [0, 5], [5, 0]] {
            flip_new(alloc, size).unwrap();
        }
    }
}

/// Images in unified memory give the same bytes as device images, in any pairing
/// and on two streams. They are filled and read with device-side copies only, see
/// `resize_unified_matches_device`.
#[test]
fn horizontal_flip_u8_unified_matches_device() {
    fn check<const C: usize>() {
        let s1 = default_stream();
        let s2 = s1.context().new_stream().unwrap();
        let host = test_image::<C>(641, 479);
        let (size, want) = (host.size(), cpu_flip(&host));
        for (src_stream, dst_stream) in [(&s1, &s1), (&s1, &s2), (&s2, &s1)] {
            let device = host.to_cuda(src_stream).unwrap();
            let unified = host.to_cuda_unified(src_stream).unwrap();
            for src in [&device, &unified] {
                for alloc in [Image::zeros_cuda as Alloc<u8, C>, Image::zeros_cuda_unified] {
                    let mut dst = alloc(size, dst_stream).unwrap();
                    horizontal_flip(src, &mut dst).unwrap();
                    let out = dst.to_host_image(dst_stream).unwrap();
                    assert!(out.as_slice() == want, "{C} channels");
                }
            }
        }
    }
    check::<1>();
    check::<3>();
    check::<4>();
}
