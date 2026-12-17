//! `launch_apply_colormap_u8` and device `apply_colormap` vs the CPU path.

use super::*;
use crate::cuda::color::test_utils::{default_stream, pattern_u8};
use cudarc::driver::DevicePtr;
use kornia_image::{Image, ImageError, ImageSize};

const COLORMAPS: [ColormapType; 4] = [
    ColormapType::Jet,
    ColormapType::Viridis,
    ColormapType::Turbo,
    ColormapType::Twilight,
];

/// Every `n mod 4` tail, block edges, 640x480 and an HD frame (+3).
fn sizes() -> impl Iterator<Item = usize> {
    (1..=8).chain([255, 256, 257, 1023, 640 * 480, 1920 * 1080 + 3])
}

/// The CPU path's output for `gray`: the public `apply_colormap` on a
/// `gray.len()` x 1 image.
fn cpu_colormap(gray: &[u8], colormap: ColormapType) -> Vec<u8> {
    let size = ImageSize {
        width: gray.len(),
        height: 1,
    };
    let src = Image::<u8, 1>::new(size, gray.to_vec()).unwrap();
    let mut dst = Image::<u8, 3>::from_size_val(size, 0).unwrap();
    crate::color::apply_colormap(&src, &mut dst, colormap).unwrap();
    dst.as_slice().to_vec()
}

/// `launch` on `gray` into a `dst` with sentinel bytes past `3 * n`, which
/// must stay untouched; returns the `3 * n` RGB bytes.
fn gpu_colormap(
    gray: &[u8],
    launch: impl Fn(
        &Arc<CudaStream>,
        &CudaSlice<u8>,
        &mut CudaSlice<u8>,
        usize,
    ) -> Result<(), CudaColorError>,
) -> Vec<u8> {
    const PAD: usize = 9;
    const SENTINEL: u8 = 0xAB;
    let stream = default_stream();
    let n = gray.len();
    let d_src = stream.clone_htod(gray).unwrap();
    let mut d_dst = stream.clone_htod(&vec![SENTINEL; n * 3 + PAD]).unwrap();
    launch(&stream, &d_src, &mut d_dst, n).unwrap();
    let mut out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    assert!(
        out[n * 3..].iter().all(|&b| b == SENTINEL),
        "wrote past npixels (n={n})"
    );
    out.truncate(n * 3);
    out
}

/// Whether the last colormap launch on this thread ran the cuda-oxide
/// kernel (4 px/thread) or the NVRTC one (1 px/thread). Takes the record, so a
/// call that skipped the launcher can't pass on the launch before it.
fn last_launch_was_oxide() -> bool {
    match LAST_LAUNCH.take() {
        Some(PxPerThread::Four) => true,
        Some(PxPerThread::One) => false,
        None => panic!("no colormap launch on this thread"),
    }
}

/// Whether `Auto` must run the cuda-oxide kernel here: real PTX and an sm_75
/// or newer GPU.
fn auto_runs_oxide(stream: &Arc<CudaStream>) -> bool {
    !oxide::IS_STUB && stream.context().compute_capability().unwrap() >= oxide::MIN_SM
}

/// Every index 0..=255, then 37x23 `pattern_u8` bytes.
fn every_index() -> Vec<u8> {
    (0..=255).chain(pattern_u8(37 * 23)).collect()
}

/// Public launcher vs the CPU path, byte for byte: every index under
/// four colormaps; `sizes()` with no write past `3 * npixels`; then image
/// shapes (1xN, Nx1, odd, several blocks, HD) through device
/// `apply_colormap`. With real PTX on sm_75 or newer, every launch must
/// have run the cuda-oxide kernel: a failed module load fails this test
/// instead of passing on the NVRTC fallback.
#[test]
fn apply_colormap_u8_bit_exact() {
    let stream = default_stream();
    let want_oxide = auto_runs_oxide(&stream);
    let gray = every_index();
    for cm in COLORMAPS {
        let gpu = gpu_colormap(&gray, |s, src, dst, n| {
            launch_apply_colormap_u8(s, src, dst, n, cm)
        });
        assert_eq!(gpu, cpu_colormap(&gray, cm), "GPU vs CPU ({cm:?})");
        assert_eq!(last_launch_was_oxide(), want_oxide, "kernel run ({cm:?})");
    }
    let cm = ColormapType::Turbo;
    for n in sizes() {
        let gray = pattern_u8(n);
        let gpu = gpu_colormap(&gray, |s, src, dst, n| {
            launch_apply_colormap_u8(s, src, dst, n, cm)
        });
        assert_eq!(gpu, cpu_colormap(&gray, cm), "GPU vs CPU (n={n})");
        assert_eq!(last_launch_was_oxide(), want_oxide, "kernel run (n={n})");
    }

    for (width, height) in [
        (1, 1),
        (1, 7),
        (7, 1),
        (1, 4099),
        (4099, 1),
        (33, 17),
        (255, 3),
        (1919, 1081),
    ] {
        let size = ImageSize { width, height };
        let src = Image::<u8, 1>::new(size, pattern_u8(width * height)).unwrap();
        let mut cpu = Image::<u8, 3>::from_size_val(size, 0).unwrap();
        crate::color::apply_colormap(&src, &mut cpu, cm).unwrap();
        let mut gpu = Image::<u8, 3>::zeros_cuda(size, &stream).unwrap();
        crate::color::apply_colormap(&src.to_cuda(&stream).unwrap(), &mut gpu, cm).unwrap();
        let gpu = gpu.to_host_image(&stream).unwrap();
        assert_eq!(gpu.as_slice(), cpu.as_slice(), "{width}x{height}");
        assert_eq!(last_launch_was_oxide(), want_oxide, "{width}x{height}");
    }
}

/// Device images with the same pixel count but different shapes are
/// rejected before a launch, and `dst` is not written.
#[test]
fn apply_colormap_u8_shape_mismatch() {
    const SENTINEL: u8 = 0xAB;
    let stream = default_stream();
    let wide = ImageSize {
        width: 3,
        height: 2,
    };
    let tall = ImageSize {
        width: 2,
        height: 3,
    };
    let src = Image::<u8, 1>::new(wide, pattern_u8(6)).unwrap();
    let src = src.to_cuda(&stream).unwrap();
    let dst = Image::<u8, 3>::from_size_val(tall, SENTINEL).unwrap();
    let mut dst = dst.to_cuda(&stream).unwrap();
    let r = crate::color::apply_colormap(&src, &mut dst, ColormapType::Jet);
    assert!(
        matches!(r, Err(ImageError::InvalidImageSize(3, 2, 2, 3))),
        "{r:?}"
    );
    let dst = dst.to_host_image(&stream).unwrap();
    assert!(dst.as_slice().iter().all(|&b| b == SENTINEL));
}

/// Zero pixels, and a pixel count whose byte count wraps `usize` or passes
/// `u32::MAX`, are errors, not launches; none of them writes `dst`.
#[test]
fn apply_colormap_u8_degenerate_npixels() {
    const SENTINEL: u8 = 0xAB;
    let cm = ColormapType::Jet;
    let stream = default_stream();
    let d_src = stream.clone_htod(&[7u8; 4]).unwrap();
    let mut d_dst = stream.clone_htod(&[SENTINEL; 12]).unwrap();

    assert!(
        matches!(
            launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, 0, cm),
            Err(CudaColorError::Cuda(_))
        ),
        "zero pixels must be rejected"
    );

    // The first wraps 3 * n to 2.
    for n in [usize::MAX / 3 + 1, u32::MAX as usize / 3 + 1] {
        assert!(
            matches!(
                launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, n, cm),
                Err(CudaColorError::TooManyPixels { npixels }) if npixels == n
            ),
            "n={n} must be rejected"
        );
    }
    // The inclusive edge (3 * n == u32::MAX) passes the range check and
    // stops at the length check.
    let n = u32::MAX as usize / 3;
    assert!(
        matches!(
            launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, n, cm),
            Err(CudaColorError::SliceTooSmall { what: "src", .. })
        ),
        "n={n} must reach the length check"
    );
    let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out, [SENTINEL; 12], "a rejected launch must not write");
}

/// The NVRTC fallback (pre-sm_75 GPUs, stub PTX, a failed module load),
/// forced here, matches the CPU path byte for byte on every index and
/// on `sizes()`.
#[test]
fn apply_colormap_u8_nvrtc_fallback_bit_exact() {
    let nvrtc = ColormapKernel::Nvrtc;
    let gray = every_index();
    for cm in COLORMAPS {
        let gpu = gpu_colormap(&gray, |s, src, dst, n| {
            launch_apply_colormap_u8_with(s, src, dst, n, cm, nvrtc)
        });
        assert_eq!(gpu, cpu_colormap(&gray, cm), "NVRTC vs CPU ({cm:?})");
    }
    let cm = ColormapType::Turbo;
    for n in sizes() {
        let gray = pattern_u8(n);
        let gpu = gpu_colormap(&gray, |s, src, dst, n| {
            launch_apply_colormap_u8_with(s, src, dst, n, cm, nvrtc)
        });
        assert_eq!(gpu, cpu_colormap(&gray, cm), "NVRTC vs CPU (n={n})");
    }
}

/// `Auto` picks the cuda-oxide kernel (4 px/thread) when it loads, and the
/// NVRTC one (1 px/thread) without real PTX.
#[test]
fn apply_colormap_u8_kernel_selection() {
    let stream = default_stream();
    // First, so a successful load is cached before `Auto` asks for it.
    let loaded = oxide::__private::kernel(&stream, oxide::entry::APPLY_COLORMAP_U8);
    let (auto, auto_px) = apply_colormap_u8_kernel(&stream, ColormapKernel::Auto).unwrap();
    let (nvrtc, nvrtc_px) = apply_colormap_u8_kernel(&stream, ColormapKernel::Nvrtc).unwrap();
    assert!(matches!(nvrtc_px, PxPerThread::One));
    if let Ok(k) = loaded {
        assert!(std::ptr::eq(auto, k) && !std::ptr::eq(auto, nvrtc));
        assert!(matches!(auto_px, PxPerThread::Four));
    }
    if oxide::IS_STUB {
        assert!(std::ptr::eq(auto, nvrtc), "stub PTX must use NVRTC");
    }
}

/// Slices aliasing allocations at unaligned offsets (as `from_dlpack`
/// builds for a sliced tensor) match the CPU path under both kernels, the
/// public launcher runs the same one as for aligned buffers, and nothing
/// outside `dst` is written.
#[test]
fn apply_colormap_u8_misaligned_alias() {
    const SENTINEL: u8 = 0xAB;
    // Two full blocks of 1024 pixels and part of a third.
    let n: usize = 2 * 1024 + 37;
    let cm = ColormapType::Jet;
    let stream = default_stream();
    let gray = pattern_u8(n + 4);
    for which in [ColormapKernel::Auto, ColormapKernel::Nvrtc] {
        let want_oxide = matches!(which, ColormapKernel::Auto) && auto_runs_oxide(&stream);
        for (src_off, dst_off) in [(1usize, 0usize), (0, 1), (3, 2), (2, 0)] {
            let d_src = stream.clone_htod(&gray).unwrap();
            let d_dst = stream.clone_htod(&vec![SENTINEL; 3 * n + 4]).unwrap();
            let src_base = d_src.device_ptr(&stream).0;
            let dst_base = d_dst.device_ptr(&stream).0;
            // SAFETY: both aliases stay inside the live allocations above and
            // are leaked below, so they never free memory they do not own.
            let src = unsafe { stream.upgrade_device_ptr::<u8>(src_base + src_off as u64, n) };
            // SAFETY: as above, for the destination alias.
            let mut dst =
                unsafe { stream.upgrade_device_ptr::<u8>(dst_base + dst_off as u64, 3 * n) };
            let r = launch_apply_colormap_u8_with(&stream, &src, &mut dst, n, cm, which);
            src.leak();
            dst.leak();
            r.unwrap();
            let case = format!("oxide={want_oxide}, offsets ({src_off}, {dst_off})");
            assert_eq!(last_launch_was_oxide(), want_oxide, "kernel run ({case})");
            let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
            stream.synchronize().unwrap();
            let (head, rest) = out.split_at(dst_off);
            let (rgb, tail) = rest.split_at(3 * n);
            assert_eq!(rgb, cpu_colormap(&gray[src_off..src_off + n], cm), "{case}");
            assert!(
                head.iter().chain(tail).all(|&b| b == SENTINEL),
                "wrote outside dst ({case})"
            );
        }
    }
}

/// A launch waits for a write to `src` still queued on another stream, and a
/// read of `dst` on a third stream waits for the launch.
#[test]
fn apply_colormap_u8_orders_streams() {
    let cm = ColormapType::Jet;
    let ctx = default_stream().context().clone();
    let [writer, launcher, reader] = [(); 3].map(|()| ctx.new_stream().unwrap());
    let gray = pattern_u8(4099);
    let n = gray.len();
    let staged = writer.clone_htod(&gray).unwrap();
    let mut src = writer.alloc_zeros::<u8>(n).unwrap();
    let mut dst = launcher.alloc_zeros::<u8>(3 * n).unwrap();
    // Loads the kernel and the LUT, so that the launch below is immediate.
    launch_apply_colormap_u8(&launcher, &src, &mut dst, n, cm).unwrap();
    for stream in [&writer, &launcher] {
        stream.synchronize().unwrap();
    }

    // Keeps `writer` busy for milliseconds before it writes `src`.
    let mut busy = writer.alloc_zeros::<u8>(32 << 20).unwrap();
    for _ in 0..64 {
        writer.memset_zeros(&mut busy).unwrap();
    }
    writer.memcpy_dtod(&staged, &mut src).unwrap();
    launch_apply_colormap_u8(&launcher, &src, &mut dst, n, cm).unwrap();
    let out: Vec<u8> = reader.clone_dtoh(&dst).unwrap();
    reader.synchronize().unwrap();
    assert_eq!(out, cpu_colormap(&gray, cm));
}
