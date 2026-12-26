use super::*;
use crate::color::ConvertColor;
use crate::cuda::color::test_utils::{default_stream, pattern_u8};
use cudarc::driver::DevicePtr;
use kornia_image::color_spaces::{Bgra8, Rgb8, Rgba8};
use kornia_image::{Image, ImageSize};

const PAD: usize = 12;
const SENTINEL: u8 = 0xA5;

/// Unwind-safe wrapper around a non-owning `CudaSlice` alias so an assertion
/// panic never calls `cuMemFree` on borrowed memory.
struct AliasSlice {
    slice: Option<CudaSlice<u8>>,
}

impl AliasSlice {
    /// # Safety
    ///
    /// `[ptr, ptr + len)` must stay inside a live CUDA allocation for the
    /// lifetime of this guard.
    unsafe fn new(stream: &Arc<CudaStream>, ptr: u64, len: usize) -> Self {
        Self {
            // SAFETY: upheld by caller; `Drop` leaks the alias instead of freeing.
            slice: Some(unsafe { stream.upgrade_device_ptr::<u8>(ptr, len) }),
        }
    }

    fn as_ref(&self) -> &CudaSlice<u8> {
        self.slice.as_ref().expect("alias alive")
    }

    fn as_mut(&mut self) -> &mut CudaSlice<u8> {
        self.slice.as_mut().expect("alias alive")
    }
}

impl Drop for AliasSlice {
    fn drop(&mut self) {
        if let Some(s) = self.slice.take() {
            s.leak();
        }
    }
}

fn cpu_strip(rgba_or_bgra: &[u8], width: usize, height: usize, swapped: bool) -> Vec<u8> {
    let size = ImageSize { width, height };
    let src = Image::<u8, 4>::new(size, rgba_or_bgra.to_vec()).unwrap();
    let mut dst = Image::<u8, 3>::from_size_val(size, 0).unwrap();
    if swapped {
        crate::color::rgb_from_bgra(&src, &mut dst, None).unwrap();
    } else {
        crate::color::rgb_from_rgba(&src, &mut dst, None).unwrap();
    }
    dst.as_slice().to_vec()
}

fn assert_auto_picks_oxide(stream: &Arc<CudaStream>, swapped: bool) {
    let cc = stream.context().compute_capability().unwrap();
    if !oxide::IS_STUB && cc >= oxide::MIN_SM {
        let entry = if swapped {
            oxide::entry::RGB_FROM_BGRA_U8
        } else {
            oxide::entry::RGB_FROM_RGBA_U8
        };
        let loaded = oxide::__private::kernel(stream, entry)
            .expect("real PTX on sm_75+ must load the cuda-oxide entry");
        let (auto, px) = strip_u8_kernel(stream, swapped, StripU8Kernel::Auto).unwrap();
        assert!(
            std::ptr::eq(auto, loaded) && matches!(px, PxPerThread::Four),
            "Auto must select the cuda-oxide 4-px/thread kernel (swapped={swapped})"
        );
    }
}

fn check_strip_parity(stream: &Arc<CudaStream>, swapped: bool, which: StripU8Kernel) {
    // Every tail residue (1..=8), partial blocks, odd sizes, 640x480, and HD+tail.
    for n in (1..=8).chain([1023, 37 * 23, 640 * 480, 1920 * 1080 + 3]) {
        let src = pattern_u8(n * 4);
        let cpu = cpu_strip(&src, n, 1, swapped);

        let d_src = stream.clone_htod(&src).unwrap();
        let mut d_dst = stream.clone_htod(&vec![SENTINEL; n * 3 + PAD]).unwrap();
        match which {
            StripU8Kernel::Auto => {
                launch_rgb_from_rgba_u8(stream, &d_src, &mut d_dst, n, swapped, None).unwrap();
            }
            StripU8Kernel::Nvrtc => {
                launch_rgb_from_rgba_u8_with(
                    stream,
                    &d_src,
                    &mut d_dst,
                    n,
                    swapped,
                    None,
                    StripU8Kernel::Nvrtc,
                )
                .unwrap();
            }
        }
        let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert!(
            out[n * 3..].iter().all(|&b| b == SENTINEL),
            "wrote past npixels (swapped={swapped}, n={n})"
        );
        assert_eq!(
            out[..n * 3],
            cpu[..],
            "GPU vs CPU (swapped={swapped}, n={n})"
        );
    }
}

fn check_convert_shapes(stream: &Arc<CudaStream>, swapped: bool) {
    for (width, height) in [
        (1, 1),
        (1, 7),
        (7, 1),
        (1, 4099),
        (4099, 1),
        (33, 17),
        (255, 3),
        (1025, 1),
        (1920, 1080),
    ] {
        let size = ImageSize { width, height };
        let data = pattern_u8(width * height * 4);
        if swapped {
            let src = Bgra8::from_size_vec(size, data).unwrap();
            let mut cpu = Rgb8::from_size_val(size, 0).unwrap();
            src.convert(&mut cpu).unwrap();
            let mut gpu = Rgb8::zeros_cuda(size, stream).unwrap();
            src.to_cuda(stream).unwrap().convert(&mut gpu).unwrap();
            let gpu = gpu.to_host(stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "bgra->rgb {width}x{height}");
        } else {
            let src = Rgba8::from_size_vec(size, data).unwrap();
            let mut cpu = Rgb8::from_size_val(size, 0).unwrap();
            src.convert(&mut cpu).unwrap();
            let mut gpu = Rgb8::zeros_cuda(size, stream).unwrap();
            src.to_cuda(stream).unwrap().convert(&mut gpu).unwrap();
            let gpu = gpu.to_host(stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "rgba->rgb {width}x{height}");
        }
    }
}

/// Public launcher vs public CPU `rgb_from_rgba`, byte for byte: every
/// `n mod 4` tail, odd sizes, 640x480, HD+3 with sentinel-filled oversized
/// `dst`, and 1xN / Nx1 / odd / HD shapes through device `ConvertColor`.
#[test]
fn rgb_from_rgba_u8_bit_exact() {
    let stream = default_stream();
    assert_auto_picks_oxide(&stream, false);
    check_strip_parity(&stream, false, StripU8Kernel::Auto);
    check_convert_shapes(&stream, false);
}

/// Public launcher vs public CPU `rgb_from_bgra`, byte for byte: every
/// `n mod 4` tail, odd sizes, 640x480, HD+3 with sentinel-filled oversized
/// `dst`, and 1xN / Nx1 / odd / HD shapes through device `ConvertColor`.
#[test]
fn rgb_from_bgra_u8_bit_exact() {
    let stream = default_stream();
    assert_auto_picks_oxide(&stream, true);
    check_strip_parity(&stream, true, StripU8Kernel::Auto);
    check_convert_shapes(&stream, true);
}

/// Forced NVRTC fallback for `rgb_from_rgba_u8` matches public CPU
/// `rgb_from_rgba` byte for byte on every tail and guard sentinel.
#[test]
fn rgb_from_rgba_u8_nvrtc_fallback_bit_exact() {
    let stream = default_stream();
    check_strip_parity(&stream, false, StripU8Kernel::Nvrtc);
}

/// Forced NVRTC fallback for `rgb_from_bgra_u8` matches public CPU
/// `rgb_from_bgra` byte for byte on every tail and guard sentinel.
#[test]
fn rgb_from_bgra_u8_nvrtc_fallback_bit_exact() {
    let stream = default_stream();
    check_strip_parity(&stream, true, StripU8Kernel::Nvrtc);
}

/// Zero pixels and overflowing pixel counts (`4 * n > u32::MAX` or wrapping
/// `usize`) return `Err` without writing `dst`.
#[test]
fn rgb_from_rgba_u8_degenerate_npixels() {
    let stream = default_stream();
    let d_src = stream.clone_htod(&[7u8; 16]).unwrap();
    let mut d_dst = stream.clone_htod(&[SENTINEL; 12]).unwrap();
    let mut d_dst_short = stream.clone_htod(&[SENTINEL; 11]).unwrap();

    for (swapped, bg) in [
        (false, None),
        (true, None),
        (false, Some([1, 2, 3])),
        (true, Some([1, 2, 3])),
    ] {
        assert!(
            matches!(
                launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst, 0, swapped, bg),
                Err(CudaColorError::Cuda(_))
            ),
            "zero pixels must fail (swapped={swapped}, bg={bg:?})"
        );
        // The first wraps 4 * n; the second passes u32::MAX.
        for n in [usize::MAX / 4 + 1, u32::MAX as usize / 4 + 1] {
            assert!(
                matches!(
                    launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst, n, swapped, bg),
                    Err(CudaColorError::TooManyPixels { npixels }) if npixels == n
                ),
                "n={n} must be rejected (swapped={swapped}, bg={bg:?})"
            );
        }
        // Inclusive edge (4 * n <= u32::MAX) passes range check and hits length check.
        let n = u32::MAX as usize / 4;
        assert!(
            matches!(
                launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst, n, swapped, bg),
                Err(CudaColorError::SliceTooSmall { what: "src", .. })
            ),
            "n={n} must reach length check (swapped={swapped}, bg={bg:?})"
        );
        // Valid src (16 bytes for n=4) with short dst (11 < 12 bytes) hits dst length check.
        assert!(
            matches!(
                launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst_short, 4, swapped, bg),
                Err(CudaColorError::SliceTooSmall {
                    what: "dst",
                    got: 11,
                    need: 12,
                })
            ),
            "short dst must fail (swapped={swapped}, bg={bg:?})"
        );
    }

    let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
    let out_short: Vec<u8> = stream.clone_dtoh(&d_dst_short).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out, [SENTINEL; 12], "rejected launches must not write dst");
    assert_eq!(
        out_short, [SENTINEL; 11],
        "rejected launches must not write short dst"
    );
}

/// `Auto` picks the 4-px/thread cuda-oxide kernel when it loads, and falls back
/// to the 1-px/thread NVRTC kernel otherwise.
#[test]
fn rgb_from_rgba_u8_kernel_selection() {
    let stream = default_stream();
    for (swapped, entry) in [
        (false, oxide::entry::RGB_FROM_RGBA_U8),
        (true, oxide::entry::RGB_FROM_BGRA_U8),
    ] {
        let loaded = oxide::__private::kernel(&stream, entry);
        let (auto, auto_px) = strip_u8_kernel(&stream, swapped, StripU8Kernel::Auto).unwrap();
        let (nvrtc, nvrtc_px) = strip_u8_kernel(&stream, swapped, StripU8Kernel::Nvrtc).unwrap();
        assert!(matches!(nvrtc_px, PxPerThread::One));
        if let Ok(k) = loaded {
            assert!(std::ptr::eq(auto, k) && !std::ptr::eq(auto, nvrtc));
            assert!(matches!(auto_px, PxPerThread::Four));
        }
        if oxide::IS_STUB {
            assert!(std::ptr::eq(auto, nvrtc));
            assert!(matches!(auto_px, PxPerThread::One));
        }
    }
}

/// Odd-offset slices (e.g. DLPack views) stay byte-exact under both cuda-oxide
/// (block-stride byte path) and NVRTC, without writing past `3 * npixels`.
#[test]
fn rgb_from_rgba_u8_misaligned_alias() {
    let stream = default_stream();
    for swapped in [false, true] {
        assert_auto_picks_oxide(&stream, swapped);
        for n in [1, 3, 5, 7, 300, 1025] {
            let src = pattern_u8(n * 4);
            let cpu = cpu_strip(&src, n, 1, swapped);
            for (src_off, dst_off) in [(1u64, 0u64), (0, 1), (1, 1), (2, 3)] {
                let mut src_buf = vec![0xEEu8; src_off as usize + n * 4 + 4];
                src_buf[src_off as usize..src_off as usize + n * 4].copy_from_slice(&src);
                let d_src = stream.clone_htod(&src_buf).unwrap();
                let src_base = d_src.device_ptr(&stream).0;
                stream.synchronize().unwrap();

                for which in [StripU8Kernel::Auto, StripU8Kernel::Nvrtc] {
                    // Reset dst to sentinel before each run.
                    let d_dst_run = stream
                        .clone_htod(&vec![SENTINEL; dst_off as usize + n * 3 + PAD])
                        .unwrap();
                    let dst_run_base = d_dst_run.device_ptr(&stream).0;
                    stream.synchronize().unwrap();
                    {
                        // SAFETY: aliases stay inside `d_src` and `d_dst_run` above.
                        let a_src = unsafe { AliasSlice::new(&stream, src_base + src_off, n * 4) };
                        // SAFETY: as above, for the destination alias.
                        let mut a_dst = unsafe {
                            AliasSlice::new(&stream, dst_run_base + dst_off, n * 3 + PAD)
                        };
                        launch_rgb_from_rgba_u8_with(
                            &stream,
                            a_src.as_ref(),
                            a_dst.as_mut(),
                            n,
                            swapped,
                            None,
                            which,
                        )
                        .unwrap();
                    }
                    let out: Vec<u8> = stream.clone_dtoh(&d_dst_run).unwrap();
                    stream.synchronize().unwrap();
                    let d0 = dst_off as usize;
                    assert!(
                        out[..d0].iter().all(|&b| b == SENTINEL),
                        "wrote before dst offset"
                    );
                    assert_eq!(&out[d0..d0 + n * 3], &cpu[..], "unaligned mismatch");
                    assert!(
                        out[d0 + n * 3..].iter().all(|&b| b == SENTINEL),
                        "wrote past npixels"
                    );
                }
            }
        }
    }
}

/// Passing typed `CudaSlice` operands preserves cudarc stream ordering when
/// `src` is uploaded on a producer stream and `dst` is read on a consumer stream.
#[test]
fn rgb_from_rgba_u8_orders_streams() {
    let ctx = default_stream().context().clone();
    let producer = ctx.new_stream().unwrap();
    let worker = ctx.new_stream().unwrap();
    let consumer = ctx.new_stream().unwrap();

    let n = 640 * 480 + 3;
    let src = pattern_u8(n * 4);
    for swapped in [false, true] {
        let cpu = cpu_strip(&src, n, 1, swapped);

        let d_src = producer.clone_htod(&src).unwrap();
        let mut d_dst = producer.alloc_zeros::<u8>(n * 3).unwrap();
        launch_rgb_from_rgba_u8(&worker, &d_src, &mut d_dst, n, swapped, None).unwrap();
        let out: Vec<u8> = consumer.clone_dtoh(&d_dst).unwrap();
        consumer.synchronize().unwrap();
        assert_eq!(out, cpu, "stream order mismatch (swapped={swapped})");
    }
}

/// Device `ConvertColor` rejects mismatched shapes with equal pixel counts and
/// rejects mixed host/device operands with `ImageError::MixedResidency`.
#[test]
fn rgb_from_rgba_u8_shape_and_residency() {
    use kornia_image::ImageError;

    let stream = default_stream();
    let s4x1 = ImageSize {
        width: 4,
        height: 1,
    };
    let s1x4 = ImageSize {
        width: 1,
        height: 4,
    };

    let d_rgba = Rgba8::zeros_cuda(s4x1, &stream).unwrap();
    let mut d_rgb_bad = Rgb8::zeros_cuda(s1x4, &stream).unwrap();
    assert!(matches!(
        d_rgba.convert(&mut d_rgb_bad),
        Err(ImageError::InvalidImageSize(4, 1, 1, 4))
    ));

    let d_bgra = Bgra8::zeros_cuda(s4x1, &stream).unwrap();
    assert!(matches!(
        d_bgra.convert(&mut d_rgb_bad),
        Err(ImageError::InvalidImageSize(4, 1, 1, 4))
    ));

    let mut host_rgb = Rgb8::from_size_val(s4x1, 0).unwrap();
    assert!(matches!(
        d_rgba.convert(&mut host_rgb),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        d_bgra.convert(&mut host_rgb),
        Err(ImageError::MixedResidency)
    ));
}
