use super::*;
use crate::color::{bgra_from_rgb, rgba_from_rgb, ConvertColor};
use crate::cuda::color::test_utils::{default_stream, pattern_u8};
use cudarc::driver::DevicePtr;
use kornia_image::color_spaces::{Bgra8, Rgb8, Rgba8};
use kornia_image::{Image, ImageSize};

const BOTH: [Expand; 2] = [Expand::Rgba, Expand::Bgra];

/// Fills `dst` before a launch; bytes the launch must not touch still hold it after.
const SENTINEL: u8 = 0xA5;

/// The public CPU path over all the pixels in `rgb`.
fn cpu_expand(which: Expand, rgb: &[u8]) -> Vec<u8> {
    let size = ImageSize {
        width: rgb.len() / 3,
        height: 1,
    };
    let src = Image::<u8, 3>::new(size, rgb.to_vec()).unwrap();
    let mut dst = Image::<u8, 4>::from_size_val(size, 0).unwrap();
    match which {
        Expand::Rgba => rgba_from_rgb(&src, &mut dst).unwrap(),
        Expand::Bgra => bgra_from_rgb(&src, &mut dst).unwrap(),
    }
    dst.as_slice().to_vec()
}

/// The public launcher for `which`.
fn launch_public(
    which: Expand,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    match which {
        Expand::Rgba => launch_rgba_from_rgb_u8(stream, src, dst, npixels),
        Expand::Bgra => launch_bgra_from_rgb_u8(stream, src, dst, npixels),
    }
}

/// Where real PTX can load, the launcher's own selector must return it: on the
/// fallback alone, parity would say nothing about the cuda-oxide kernel.
fn assert_selects_oxide(stream: &Arc<CudaStream>, which: Expand) {
    let sm = stream.context().compute_capability().unwrap();
    if oxide::IS_STUB || sm < oxide::MIN_SM {
        return;
    }
    let entry = match which {
        Expand::Rgba => "rgba_from_rgb_u8",
        Expand::Bgra => "bgra_from_rgb_u8",
    };
    let loaded = oxide::__private::kernel(stream, entry).unwrap();
    let (selected, px) = expand_u8_kernel(stream, which).unwrap();
    assert!(std::ptr::eq(selected, loaded), "{entry} ran the fallback");
    assert!(matches!(px, PxPerThread::FourAnyAlign));
}

/// `launch` vs the CPU path: every `n mod 4` tail, partial and many blocks, and
/// an HD frame plus a tail, with `dst` longer than the output.
fn check_parity(
    stream: &Arc<CudaStream>,
    which: Expand,
    launch: impl Fn(&CudaSlice<u8>, &mut CudaSlice<u8>, usize) -> Result<(), CudaColorError>,
) {
    const PAD: usize = 13;
    for n in (1..=8).chain([1021, 1023, 1025, 37 * 23, 640 * 480, 1920 * 1080 + 3]) {
        let rgb = pattern_u8(n * 3);
        let cpu = cpu_expand(which, &rgb);

        let src = stream.clone_htod(&rgb).unwrap();
        let mut dst = stream.clone_htod(&vec![SENTINEL; n * 4 + PAD]).unwrap();
        launch(&src, &mut dst, n).unwrap();
        let out: Vec<u8> = stream.clone_dtoh(&dst).unwrap();
        stream.synchronize().unwrap();

        let (pixels, pad) = out.split_at(n * 4);
        // The index, not both buffers: they are 8 MB at HD.
        let wrong = pixels.iter().zip(&cpu).position(|(gpu, cpu)| gpu != cpu);
        assert_eq!(wrong, None, "first byte that differs from the CPU (n={n})");
        assert_eq!(pad, [SENTINEL; PAD], "wrote past npixels (n={n})");
    }
}

/// Device `ConvertColor` vs the host one on 1xN, Nx1 and odd shapes.
macro_rules! check_shapes {
    ($stream:expr, $out:ty) => {
        for (width, height) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (1, 4099),
            (4099, 1),
            (33, 17),
            (255, 3),
        ] {
            let size = ImageSize { width, height };
            let rgb = Rgb8::from_size_vec(size, pattern_u8(width * height * 3)).unwrap();
            let mut cpu = <$out>::from_size_val(size, 0).unwrap();
            rgb.convert(&mut cpu).unwrap();
            let mut gpu = <$out>::zeros_cuda(size, $stream).unwrap();
            rgb.to_cuda($stream).unwrap().convert(&mut gpu).unwrap();
            let gpu = gpu.to_host($stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "{width}x{height}");
        }
    };
}

#[test]
fn rgba_from_rgb_u8_bit_exact() {
    let stream = default_stream();
    assert_selects_oxide(&stream, Expand::Rgba);
    check_parity(&stream, Expand::Rgba, |src, dst, n| {
        launch_rgba_from_rgb_u8(&stream, src, dst, n)
    });
    check_shapes!(&stream, Rgba8);
}

#[test]
fn bgra_from_rgb_u8_bit_exact() {
    let stream = default_stream();
    assert_selects_oxide(&stream, Expand::Bgra);
    check_parity(&stream, Expand::Bgra, |src, dst, n| {
        launch_bgra_from_rgb_u8(&stream, src, dst, n)
    });
    check_shapes!(&stream, Bgra8);
}

/// Launches the fallback (pre-sm_75 GPUs, stub PTX, a failed module load) as
/// [`expand_u8_kernel`] returns it, also where the cuda-oxide kernel loads.
fn check_nvrtc(which: Expand) {
    let stream = default_stream();
    let (kernel, px) = expand_u8_nvrtc(&stream, which).unwrap();
    check_parity(&stream, which, |src, dst, n| {
        launch_map(kernel, &stream, src, dst, n, 3, 4, px)
    });
}

#[test]
fn rgba_from_rgb_u8_nvrtc_fallback_bit_exact() {
    check_nvrtc(Expand::Rgba);
}

#[test]
fn bgra_from_rgb_u8_nvrtc_fallback_bit_exact() {
    check_nvrtc(Expand::Bgra);
}

/// Zero pixels is a no-op; a count whose byte count wraps `usize` or passes
/// `u32::MAX` and a buffer one byte short are errors. None of them writes.
#[test]
fn expand_u8_degenerate_npixels() {
    let stream = default_stream();
    let src = stream.clone_htod(&[7u8; 12]).unwrap();
    let src_short = stream.clone_htod(&[7u8; 11]).unwrap();
    let mut dst = stream.clone_htod(&[SENTINEL; 16]).unwrap();
    let mut dst_short = stream.clone_htod(&[SENTINEL; 15]).unwrap();

    for which in BOTH {
        launch_public(which, &stream, &src, &mut dst, 0).unwrap();

        // The first wraps 4 * n to 0.
        for n in [usize::MAX / 4 + 1, u32::MAX as usize / 4 + 1] {
            let r = launch_public(which, &stream, &src, &mut dst, n);
            assert!(
                matches!(r, Err(CudaColorError::TooManyPixels { npixels }) if npixels == n),
                "n={n}: {r:?}"
            );
        }
        // The largest count in range stops at the length check instead.
        let r = launch_public(which, &stream, &src, &mut dst, u32::MAX as usize / 4);
        assert!(
            matches!(r, Err(CudaColorError::SliceTooSmall { what: "src", .. })),
            "{r:?}"
        );

        for (src, dst, short) in [
            (&src_short, &mut dst, ("src", 11, 12)),
            (&src, &mut dst_short, ("dst", 15, 16)),
        ] {
            let r = launch_public(which, &stream, src, dst, 4);
            assert!(
                matches!(r, Err(CudaColorError::SliceTooSmall { what, got, need })
                    if (what, got, need) == short),
                "{r:?}"
            );
        }
    }

    for buf in [&dst, &dst_short] {
        let out: Vec<u8> = stream.clone_dtoh(buf).unwrap();
        stream.synchronize().unwrap();
        assert!(out.iter().all(|&b| b == SENTINEL), "wrote dst: {out:?}");
    }
}

/// Slices at odd offsets (as `from_dlpack` builds for a sliced tensor) stay
/// byte-exact, and nothing outside the `dst` slice is written.
#[test]
fn expand_u8_misaligned_alias() {
    let stream = default_stream();
    for which in BOTH {
        // One quad and less, and pixel counts that end inside a block of 256
        // threads: the unaligned path strides by the block.
        for n in [1, 3, 4, 5, 255, 300, 1025, 2049] {
            for (src_off, dst_off) in [(1, 0), (0, 1), (1, 1), (2, 3), (3, 2)] {
                let src_bytes = pattern_u8(src_off + n * 3);
                let mut expected = vec![SENTINEL; dst_off + n * 4 + 5];
                expected[dst_off..dst_off + n * 4]
                    .copy_from_slice(&cpu_expand(which, &src_bytes[src_off..]));

                let src_buf = stream.clone_htod(&src_bytes).unwrap();
                let dst_buf = stream.clone_htod(&vec![SENTINEL; expected.len()]).unwrap();
                let src_ptr = src_buf.device_ptr(&stream).0 + src_off as u64;
                let dst_ptr = dst_buf.device_ptr(&stream).0 + dst_off as u64;
                // SAFETY: the alias ends where `src_buf` does, `src_buf` outlives
                // it, and it is leaked below, so it never frees that memory.
                let src = unsafe { stream.upgrade_device_ptr::<u8>(src_ptr, n * 3) };
                // SAFETY: as above, inside `dst_buf`.
                let mut dst = unsafe { stream.upgrade_device_ptr::<u8>(dst_ptr, n * 4) };
                let r = launch_public(which, &stream, &src, &mut dst, n);
                src.leak();
                dst.leak();
                r.unwrap();

                let out: Vec<u8> = stream.clone_dtoh(&dst_buf).unwrap();
                stream.synchronize().unwrap();
                assert!(out == expected, "n={n} src+{src_off} dst+{dst_off}");
            }
        }
    }
}
