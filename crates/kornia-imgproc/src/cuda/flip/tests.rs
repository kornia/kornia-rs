use std::mem::ManuallyDrop;

use cudarc::driver::DevicePtr;
use kornia_image::ImageSize;

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::flip::{horizontal_flip, vertical_flip};

const SENTINEL: u8 = 0xA5;

/// The public function for `flip`.
fn run_flip<T, const C: usize>(
    flip: Flip,
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + 'static,
{
    match flip {
        Flip::Horizontal => horizontal_flip(src, dst),
        Flip::Vertical => vertical_flip(src, dst),
    }
}

/// An image that shows a pixel read from the wrong place: with 3 or more channels
/// all pixels differ, with fewer equal pixels are unevenly spaced.
fn test_image<const C: usize>(width: usize, height: usize) -> Image<u8, C> {
    let data = (0..(width * height) as u32)
        .flat_map(|i| {
            // High bytes first: the lowest one repeats every 256 pixels.
            let pixel = i.wrapping_mul(0x9E37_79B1).to_be_bytes();
            pixel.into_iter().cycle().take(C)
        })
        .collect();
    Image::new(ImageSize { width, height }, data).unwrap()
}

fn cpu_flip<const C: usize>(flip: Flip, src: &Image<u8, C>) -> Vec<u8> {
    let mut dst = Image::<u8, C>::from_size_val(src.size(), 0).unwrap();
    run_flip(flip, src, &mut dst).unwrap();
    dst.as_slice().to_vec()
}

/// Launch on slices that start `src_off` and `dst_off` bytes into their buffers
/// and compare with the CPU path; no byte around `dst` may change.
fn check_launch<const C: usize>(
    flip: Flip,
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
    launch_flip_u8(&stream, &a_src, &mut a_dst, dims, C, flip, which).unwrap();

    let out = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let (before, rest) = out.split_at(dst_off);
    let (image, after) = rest.split_at(n);
    let what = format!("{flip:?} {width}x{height}x{C}, offsets {src_off} and {dst_off}");
    // Not `assert_eq!`, which would print whole images.
    assert!(image == cpu_flip(flip, &src), "GPU != CPU: {what}");
    assert!(
        before.iter().chain(after).all(|&b| b == SENTINEL),
        "wrote outside dst: {what}"
    );
}

/// Every width up to 300 (all remainders of what a thread writes, 4 pixels or 8
/// bytes, and of what a block spans, 128 pixels or 256 bytes), every height up to
/// 9 (all remainders of the 4 rows of a block), one column, one row, many blocks
/// and HD.
fn check_sizes<const C: usize>(flip: Flip, which: FlipKernel) {
    for width in 1..=300 {
        check_launch::<C>(flip, (width, 3), (0, 0), which);
    }
    for height in 1..=9 {
        check_launch::<C>(flip, (5, height), (0, 0), which);
    }
    for size in [(1, 1031), (4099, 1), (641, 479), (1920, 1080)] {
        check_launch::<C>(flip, size, (0, 0), which);
    }
}

/// `Auto` picks the cuda-oxide kernels wherever they can load; otherwise the
/// parity tests would pass without them. The units per thread are written out: a
/// number too small in `KERNELS` launches more threads than needed, which changes
/// only the speed.
fn check_kernel_selection() {
    let stream = default_stream();
    let sm = stream.context().compute_capability().unwrap();
    let has_oxide = !oxide::IS_STUB && sm >= oxide::MIN_SM;
    let units_per_thread: [[u32; 2]; KERNELS.len()] = [[4, 1], [4, 1], [4, 1], [8, 8]];
    for (index, [oxide_units, nvrtc_units]) in units_per_thread.into_iter().enumerate() {
        let (entry, ..) = KERNELS[index];
        let (auto, auto_units) = flip_u8_kernel(&stream, index, FlipKernel::Auto).unwrap();
        let (nvrtc, units) = flip_u8_kernel(&stream, index, FlipKernel::Nvrtc).unwrap();
        assert_eq!(!std::ptr::eq(auto, nvrtc), has_oxide, "{entry}");
        assert_eq!(units, nvrtc_units, "{entry}");
        let want = if has_oxide { oxide_units } else { nvrtc_units };
        assert_eq!(auto_units, want, "{entry}");
    }
}

/// The launcher at all sizes, and the public function on device images.
fn check_bit_exact<const C: usize>(flip: Flip) {
    check_kernel_selection();
    check_sizes::<C>(flip, FlipKernel::Auto);
    let stream = default_stream();
    for (width, height) in [(1, 1), (127, 9), (1920, 1080)] {
        let src = test_image::<C>(width, height);
        let mut dst = Image::zeros_cuda(src.size(), &stream).unwrap();
        run_flip(flip, &src.to_cuda(&stream).unwrap(), &mut dst).unwrap();
        let out = dst.to_host_owned().unwrap();
        assert!(
            out.as_slice() == cpu_flip(flip, &src),
            "{flip:?} {width}x{height}x{C}"
        );
    }
}

#[test]
fn horizontal_flip_u8_c1_bit_exact() {
    check_bit_exact::<1>(Flip::Horizontal);
}

#[test]
fn horizontal_flip_u8_c3_bit_exact() {
    check_bit_exact::<3>(Flip::Horizontal);
}

#[test]
fn horizontal_flip_u8_c4_bit_exact() {
    check_bit_exact::<4>(Flip::Horizontal);
}

#[test]
fn vertical_flip_u8_bit_exact() {
    check_bit_exact::<1>(Flip::Vertical);
    check_bit_exact::<2>(Flip::Vertical);
    check_bit_exact::<3>(Flip::Vertical);
    check_bit_exact::<4>(Flip::Vertical);
    check_bit_exact::<5>(Flip::Vertical);
}

#[test]
fn horizontal_flip_u8_c1_nvrtc_fallback_bit_exact() {
    check_sizes::<1>(Flip::Horizontal, FlipKernel::Nvrtc);
}

#[test]
fn horizontal_flip_u8_c3_nvrtc_fallback_bit_exact() {
    check_sizes::<3>(Flip::Horizontal, FlipKernel::Nvrtc);
}

#[test]
fn horizontal_flip_u8_c4_nvrtc_fallback_bit_exact() {
    check_sizes::<4>(Flip::Horizontal, FlipKernel::Nvrtc);
}

#[test]
fn vertical_flip_u8_nvrtc_fallback_bit_exact() {
    check_sizes::<1>(Flip::Vertical, FlipKernel::Nvrtc);
    check_sizes::<2>(Flip::Vertical, FlipKernel::Nvrtc);
    check_sizes::<3>(Flip::Vertical, FlipKernel::Nvrtc);
    check_sizes::<4>(Flip::Vertical, FlipKernel::Nvrtc);
    check_sizes::<5>(Flip::Vertical, FlipKernel::Nvrtc);
}

/// Slices at every offset from a word (a DLPack view can start at any byte), at
/// widths that would otherwise take the word path and at others.
fn check_misaligned<const C: usize>(flip: Flip) {
    for src_off in 0..4 {
        for dst_off in 0..4 {
            for width in [4, 6, 7, 128, 300] {
                for which in [FlipKernel::Auto, FlipKernel::Nvrtc] {
                    check_launch::<C>(flip, (width, 3), (src_off, dst_off), which);
                }
            }
        }
    }
}

#[test]
fn horizontal_flip_u8_misaligned() {
    check_misaligned::<1>(Flip::Horizontal);
    check_misaligned::<3>(Flip::Horizontal);
    check_misaligned::<4>(Flip::Horizontal);
}

#[test]
fn vertical_flip_u8_misaligned() {
    check_misaligned::<1>(Flip::Vertical);
    check_misaligned::<2>(Flip::Vertical);
    check_misaligned::<3>(Flip::Vertical);
    check_misaligned::<4>(Flip::Vertical);
    check_misaligned::<5>(Flip::Vertical);
}

/// The most rows that the launcher accepts.
const MAX_ROWS: u32 = 65_535 * 32;

/// The tallest image for blocks of `BLOCK_ROWS`, one row more, and the tallest
/// that the launcher accepts.
fn check_tall_images(flip: Flip) {
    for height in [65_535 * 4, 65_535 * 4 + 1, MAX_ROWS as usize] {
        check_launch::<1>(flip, (3, height), (0, 0), FlipKernel::Auto);
        check_launch::<4>(flip, (1, height), (0, 0), FlipKernel::Nvrtc);
    }
}

#[test]
fn horizontal_flip_u8_tall_images() {
    check_tall_images(Flip::Horizontal);
}

#[test]
fn vertical_flip_u8_tall_images() {
    check_tall_images(Flip::Vertical);
}

/// What the launcher rejects (dimensions and channels, by the message of the
/// check that must fire) and its no-ops; none of them writes.
fn check_launcher(flip: Flip, rejected: &[((u32, u32), usize, &str)]) {
    let stream = default_stream();
    let mut bytes_12 = stream.clone_htod(&[SENTINEL; 12]).unwrap();
    let mut bytes_11 = stream.clone_htod(&[SENTINEL; 11]).unwrap();
    let auto = FlipKernel::Auto;
    for &(dims, c, message) in rejected {
        let short_dst = launch_flip_u8(&stream, &bytes_12, &mut bytes_11, dims, c, flip, auto);
        let short_src = launch_flip_u8(&stream, &bytes_11, &mut bytes_12, dims, c, flip, auto);
        for result in [short_dst, short_src] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(message), "{dims:?}x{c}: {error}");
        }
    }
    for dims in [(0, 5), (5, 0), (0, 0)] {
        launch_flip_u8(&stream, &bytes_12, &mut bytes_11, dims, 3, flip, auto).unwrap();
    }
    for buffer in [&bytes_12, &bytes_11] {
        let bytes = stream.clone_dtoh(buffer).unwrap();
        stream.synchronize().unwrap();
        assert!(bytes.iter().all(|&b| b == SENTINEL));
    }
}

#[test]
fn horizontal_flip_u8_launcher_checks() {
    let max_width = i32::MAX as u32;
    let rejected = [
        ((4, 1), 3, "a buffer is shorter than 4x1x3"),
        ((max_width, MAX_ROWS), 4, "a buffer is shorter than"),
        // 2^32 bytes, which is 0 in 32 bits.
        ((65_536, 65_536), 1, "a buffer is shorter than"),
        ((max_width + 1, 1), 1, "is too large"),
        ((1, MAX_ROWS + 1), 1, "is too large"),
        ((2, 1), 2, "Unsupported channel count 2"),
        ((0, 1), 2, "Unsupported channel count 2"),
    ];
    check_launcher(Flip::Horizontal, &rejected);
}

#[test]
fn vertical_flip_u8_launcher_checks() {
    let max_row_bytes = i32::MAX as u32;
    let rejected = [
        ((4, 1), 3, "a buffer is shorter than 4x1x3"),
        ((max_row_bytes, MAX_ROWS), 1, "a buffer is shorter than"),
        // 2^32 bytes, which is 0 in 32 bits.
        ((65_536, 65_536), 1, "a buffer is shorter than"),
        // One byte more, with a width that would be allowed.
        ((max_row_bytes / 2 + 1, 1), 2, "is too large"),
        // A row of 2^32 bytes, which is 0 in 32 bits.
        ((1 << 30, 1), 4, "is too large"),
        ((1, MAX_ROWS + 1), 1, "is too large"),
    ];
    check_launcher(Flip::Vertical, &rejected);
}

type Alloc<T, const C: usize> = fn(ImageSize, &Arc<CudaStream>) -> Result<Image<T, C>, ImageError>;

fn flip_new<T, const C: usize>(
    flip: Flip,
    alloc: Alloc<T, C>,
    size: [usize; 2],
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + 'static,
{
    let stream = default_stream();
    let mut dst = alloc(size.into(), &stream)?;
    run_flip(flip, &alloc(size.into(), &stream)?, &mut dst)
}

/// Pixel types without a GPU kernel and bad pairs return a typed error, in device
/// and in unified memory; empty images are a no-op.
fn check_errors_and_empty_images(flip: Flip) {
    let stream = default_stream();
    for alloc in [
        Image::zeros_cuda as Alloc<f32, 3>,
        Image::zeros_cuda_unified,
    ] {
        let mut host = Image::from_size_val([4, 2].into(), 0.0).unwrap();
        let mut image = alloc(host.size(), &stream).unwrap();
        // Also when paired with a host image: the pixel type is checked first.
        for result in [
            flip_new(flip, alloc, [4, 2]),
            run_flip(flip, &image, &mut host),
            run_flip(flip, &host, &mut image),
        ] {
            assert!(matches!(result, Err(ImageError::UnsupportedDevice)));
        }
    }
    for alloc in [Image::zeros_cuda as Alloc<u8, 3>, Image::zeros_cuda_unified] {
        let mut host = test_image::<3>(4, 2);
        let mut image = alloc([4, 2].into(), &stream).unwrap();
        let mut turned = alloc([2, 4].into(), &stream).unwrap();
        let to_host = run_flip(flip, &image, &mut host);
        assert!(matches!(to_host, Err(ImageError::MixedResidency)));
        let from_host = run_flip(flip, &host, &mut image);
        assert!(matches!(from_host, Err(ImageError::MixedResidency)));
        let other_size = run_flip(flip, &image, &mut turned);
        assert!(matches!(
            other_size,
            Err(ImageError::InvalidImageSize(4, 2, 2, 4))
        ));
        for size in [[0, 0], [0, 5], [5, 0]] {
            flip_new(flip, alloc, size).unwrap();
        }
    }
}

#[test]
fn horizontal_flip_device_errors_and_empty_images() {
    check_errors_and_empty_images(Flip::Horizontal);
    for alloc in [Image::zeros_cuda as Alloc<u8, 2>, Image::zeros_cuda_unified] {
        for size in [[4, 2], [0, 5]] {
            let result = flip_new(Flip::Horizontal, alloc, size);
            assert!(matches!(
                result,
                Err(ImageError::UnsupportedChannelCount(2))
            ));
        }
    }
}

#[test]
fn vertical_flip_u8_errors_and_empty_images() {
    check_errors_and_empty_images(Flip::Vertical);
}

/// Images in unified memory give the same bytes as device images, in any pairing
/// and on two streams. They are filled and read with device-side copies only, see
/// `resize_unified_matches_device`.
fn check_unified<const C: usize>(flip: Flip) {
    let s1 = default_stream();
    let s2 = s1.context().new_stream().unwrap();
    let host = test_image::<C>(641, 479);
    let (size, want) = (host.size(), cpu_flip(flip, &host));
    for (src_stream, dst_stream) in [(&s1, &s1), (&s1, &s2), (&s2, &s1)] {
        let device = host.to_cuda(src_stream).unwrap();
        let unified = host.to_cuda_unified(src_stream).unwrap();
        for src in [&device, &unified] {
            for alloc in [Image::zeros_cuda as Alloc<u8, C>, Image::zeros_cuda_unified] {
                let mut dst = alloc(size, dst_stream).unwrap();
                run_flip(flip, src, &mut dst).unwrap();
                let out = dst.to_host_image(dst_stream).unwrap();
                assert!(out.as_slice() == want, "{flip:?}, {C} channels");
            }
        }
    }
}

#[test]
fn horizontal_flip_u8_unified_matches_device() {
    check_unified::<1>(Flip::Horizontal);
    check_unified::<3>(Flip::Horizontal);
    check_unified::<4>(Flip::Horizontal);
}

#[test]
fn vertical_flip_u8_unified_matches_device() {
    check_unified::<1>(Flip::Vertical);
    check_unified::<2>(Flip::Vertical);
    check_unified::<3>(Flip::Vertical);
    check_unified::<4>(Flip::Vertical);
    check_unified::<5>(Flip::Vertical);
}
