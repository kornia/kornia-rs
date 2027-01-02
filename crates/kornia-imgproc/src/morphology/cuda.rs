//! Device adapter for [`dilate`](super::dilate) / [`erode`](super::erode) and
//! their compositions [`open`](super::open) / [`close`](super::close): routes
//! u8 device pairs to the CUDA morphology kernel.
//!
//! The CPU ops are generic over `T: Ord`; the GPU kernel is u8-only. The
//! prologue in `ops.rs` forwards ANY device-touching call here, and this
//! adapter type-checks: u8 runs the kernel, every other element type gets
//! the typed no-GPU-kernel error (never a silent host fallback, which would
//! read device pointers on the CPU).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::CudaSlice;
use kornia_image::{Image, ImageError};

use crate::color::kernel_common::check_size;
use crate::cuda::dispatch::{
    device_slices, dims_u32, no_gpu_kernel_err, pair_residency, untyped_device_err, Residency,
};
use crate::cuda::morphology::{launch_morphology_u8_cuda, MorphBorder, MorphOp};
use crate::padding::PaddingMode;

use super::kernels::Kernel;

/// Device upload of the per-channel border constant, cached per (device,
/// value, channels): Jetson pageable H2D uploads have a ~250 µs average
/// latency tail, and a warm cache keeps frame loops CUDA-Graph-capturable.
/// (The structuring element itself is baked into the kernel source and
/// cached by `cuda::morphology`.)
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct CvalKey {
    dev: usize,
    cval: [u8; 4],
    channels: usize,
}

static CVAL_CACHE: OnceLock<Mutex<HashMap<CvalKey, Arc<CudaSlice<u8>>>>> = OnceLock::new();
const CVAL_CACHE_CAP: usize = 64;

/// Most channels the device ops accept: [`morphology_device`] holds the border
/// constant in 4 bytes.
const MAX_CHANNELS: usize = 4;

/// Typed error for images with more than [`MAX_CHANNELS`] channels.
fn check_channels<const C: usize>(op_name: &str) -> Result<(), ImageError> {
    if C > MAX_CHANNELS {
        return Err(no_gpu_kernel_err(
            op_name,
            "u8 device images with 1 to 4 channels",
        ));
    }
    Ok(())
}

fn map_border(mode: PaddingMode) -> MorphBorder {
    match mode {
        PaddingMode::Constant => MorphBorder::Constant,
        PaddingMode::Replicate => MorphBorder::Replicate,
        PaddingMode::Reflect101 => MorphBorder::Reflect101,
        PaddingMode::Reflect => MorphBorder::Reflect,
        PaddingMode::Wrap => MorphBorder::Wrap,
    }
}

/// Run a device morphology op. `T` is checked at runtime: only u8 has a GPU
/// kernel. Called by the `ops.rs` prologues whenever either operand is
/// device-resident (mixed pairs get the typed error from `pair_residency`).
pub(super) fn morphology_device<T: 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
    op: MorphOp,
) -> Result<(), ImageError> {
    let op_name = match op {
        MorphOp::Dilate => "dilate",
        MorphOp::Erode => "erode",
    };
    if TypeId::of::<T>() != TypeId::of::<u8>() {
        return Err(no_gpu_kernel_err(op_name, "u8 device images"));
    }
    check_channels::<C>(op_name)?;
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            src.width(),
            src.height(),
        ));
    }
    // SAFETY: TypeId proved T == u8 and `Image<T, C>` is a repr-transparent
    // newtype over a C-independent `Tensor3<T>`; reinterpreting the element
    // type to itself is a no-op cast.
    let src8 = unsafe { &*(src as *const Image<T, C> as *const Image<u8, C>) };
    let dst8 = unsafe { &mut *(dst as *mut Image<T, C> as *mut Image<u8, C>) };
    let cval_u8: [u8; C] = unsafe { *(std::ptr::from_ref(&constant_value) as *const [u8; C]) };

    let exec = match crate::cuda::dispatch::pair_residency(src8, dst8)? {
        crate::cuda::dispatch::Residency::Device(exec) => exec,
        // The ops.rs prologue only calls in when something is device-resident,
        // so a Host classification cannot happen; keep it as a typed error
        // rather than an unreachable! for robustness.
        crate::cuda::dispatch::Residency::Host => {
            return Err(ImageError::Cuda(
                "morphology_device called with host images".into(),
            ))
        }
    };

    exec.run(|stream| {
        let (w, h) = dims_u32(src8)?;
        let ctx = stream.context();
        let (s, d) = device_slices!(src8, dst8);

        // Active taps as (dy, dx) relative offsets — the same k_data == 1
        // set the CPU samples, with the padded-coordinate shift removed.
        // They are baked into the kernel source (compiled + cached per
        // element by the launcher), so no device LUT is uploaded.
        let (pad_h, pad_w) = kernel.pad();
        let (kw, kh) = (kernel.width(), kernel.height());
        let mut taps = Vec::<i32>::new();
        for ky in 0..kh {
            for kx in 0..kw {
                if kernel.data()[ky * kw + kx] == 1 {
                    taps.push(ky as i32 - pad_h as i32);
                    taps.push(kx as i32 - pad_w as i32);
                }
            }
        }

        let mut cval4 = [0u8; 4];
        cval4[..C].copy_from_slice(&cval_u8);
        let key = CvalKey {
            dev: ctx.ordinal(),
            cval: cval4,
            channels: C,
        };
        let cache = CVAL_CACHE.get_or_init(Default::default);
        // Scoped-guard lookup: binding `.get()` inside an `if let` scrutinee
        // would keep the MutexGuard alive through the else branch and
        // deadlock on the second `lock()`.
        let cached = cache
            .lock()
            .expect("cval cache poisoned")
            .get(&key)
            .cloned();
        let cval_dev = if let Some(hit) = cached {
            hit
        } else {
            let built = Arc::new(
                stream
                    .clone_htod(&cval_u8[..])
                    .map_err(|e| ImageError::Cuda(e.to_string()))?,
            );
            // The upload above is async on THIS stream but the cache is
            // shared across streams; synchronize once before the entry
            // becomes visible so any cross-stream hit reads a completed
            // buffer (miss-only cost).
            stream
                .synchronize()
                .map_err(|e| ImageError::Cuda(e.to_string()))?;
            let mut map = cache.lock().expect("cval cache poisoned");
            if map.len() >= CVAL_CACHE_CAP {
                // Evict one entry, not the whole map — wholesale clearing
                // makes >cap working sets stampede.
                if let Some(k) = map.keys().next().copied() {
                    map.remove(&k);
                }
            }
            map.entry(key).or_insert(built).clone()
        };

        launch_morphology_u8_cuda(
            ctx,
            stream,
            s,
            d,
            w,
            h,
            C as u32,
            &taps,
            &cval_dev,
            op,
            map_border(padding_mode),
            None,
        )
        .map_err(|e| ImageError::Cuda(e.to_string()))
    })
}

/// Run a device opening (`first` = erode) or closing (`first` = dilate): two
/// [`morphology_device`] passes through a temporary on the source's stream.
///
/// The element type, the channel count, the sizes and the operand pair are
/// checked before the temporary is allocated, so a call that fails one of these
/// checks does no device work.
pub(super) fn open_close_device<T: 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
    first: MorphOp,
) -> Result<(), ImageError> {
    let (op_name, second) = match first {
        MorphOp::Erode => ("open", MorphOp::Dilate),
        MorphOp::Dilate => ("close", MorphOp::Erode),
    };
    // The downcasts succeed only for T == u8.
    let (Some(src), Some(dst), Some(&cval)) = (
        (src as &dyn Any).downcast_ref::<Image<u8, C>>(),
        (dst as &mut dyn Any).downcast_mut::<Image<u8, C>>(),
        (&constant_value as &dyn Any).downcast_ref::<[u8; C]>(),
    ) else {
        return Err(no_gpu_kernel_err(op_name, "u8 device images"));
    };
    check_channels::<C>(op_name)?;
    // Swapped so the error reports (dst, src), like the host path.
    check_size(dst, src)?;
    let Residency::Device(exec) = pair_residency(src, dst)? else {
        return Err(ImageError::Cuda(
            "open_close_device called with host images".into(),
        ));
    };

    exec.run(|stream| {
        // Dropping `tmp` right after the second launch is sound: its memory is
        // freed in stream order, after both passes. The second pass fences a
        // `dst` on another stream again, which is redundant but harmless.
        let mut tmp = Image::<u8, C>::zeros_cuda(src.size(), stream)?;
        morphology_device(src, &mut tmp, kernel, padding_mode, cval, first)?;
        morphology_device(&tmp, dst, kernel, padding_mode, cval, second)
    })
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use crate::cuda::color::test_utils::{default_stream, pattern_u8};
    use crate::morphology::{close, dilate, erode, open, Kernel, KernelShape};
    use crate::padding::PaddingMode;
    use cudarc::driver::CudaStream;
    use kornia_image::{Image, ImageError, ImageSize};
    use std::sync::Arc;

    /// Runs `dilate` and `erode` on the host and on the device and asserts the
    /// outputs are byte-equal.
    fn assert_device_equals_host<const C: usize>(
        w: usize,
        h: usize,
        kernel: &Kernel,
        mode: PaddingMode,
        cval: [u8; C],
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    ) {
        let size = ImageSize {
            width: w,
            height: h,
        };
        let src = Image::<u8, C>::new(size, pattern_u8(w * h * C)).unwrap();
        let d_src = src.to_cuda(stream).unwrap();

        for op_is_dilate in [true, false] {
            let mut cpu_dst = Image::<u8, C>::from_size_val(size, 0).unwrap();
            let mut d_dst = Image::<u8, C>::zeros_cuda(size, stream).unwrap();
            if op_is_dilate {
                dilate(&src, &mut cpu_dst, kernel, mode, cval).unwrap();
                dilate(&d_src, &mut d_dst, kernel, mode, cval).unwrap();
            } else {
                erode(&src, &mut cpu_dst, kernel, mode, cval).unwrap();
                erode(&d_src, &mut d_dst, kernel, mode, cval).unwrap();
            }
            assert_eq!(
                d_dst.to_host_owned().unwrap().as_slice(),
                cpu_dst.as_slice(),
                "{w}x{h} C={C} dilate={op_is_dilate} {mode:?}: device must equal host"
            );
        }
    }

    /// The public `dilate`/`erode`, called with device images, must be
    /// bit-identical to the host path across structuring elements, border
    /// modes (including the constant fill), and channel counts.
    #[test]
    fn public_morphology_u8_device_equals_host() {
        let stream = default_stream();

        let box3 = Kernel::new(KernelShape::Box { size: 3 });
        let cross5 = Kernel::new(KernelShape::Cross { size: 5 });
        let ellipse = Kernel::new(KernelShape::Ellipse {
            width: 5,
            height: 3,
        });

        for mode in [
            PaddingMode::Constant,
            PaddingMode::Replicate,
            PaddingMode::Reflect101,
            PaddingMode::Reflect,
            PaddingMode::Wrap,
        ] {
            assert_device_equals_host::<1>(63, 41, &box3, mode, [7], &stream);
            // C=2: the scalar kernel is per-byte generic; parity must hold
            // for channel counts outside {1, 3, 4} too (skill-audit fix).
            assert_device_equals_host::<2>(63, 41, &box3, mode, [7, 9], &stream);
            assert_device_equals_host::<3>(63, 41, &cross5, mode, [7, 200, 128], &stream);
        }
        assert_device_equals_host::<4>(
            33,
            21,
            &ellipse,
            PaddingMode::Replicate,
            [0, 1, 2, 3],
            &stream,
        );
        // Even-sized box: the pad = size/2 asymmetric-offset case.
        let box4 = Kernel::new(KernelShape::Box { size: 4 });
        assert_device_equals_host::<3>(40, 30, &box4, PaddingMode::Reflect101, [0, 0, 0], &stream);
    }

    /// Non-u8 device pairs error with the typed no-GPU-kernel message
    /// instead of reading device memory on the host.
    #[test]
    fn morphology_non_u8_device_errors() {
        let stream = default_stream();
        let size = ImageSize {
            width: 16,
            height: 16,
        };
        let src = Image::<u16, 1>::new(size, vec![0u16; 16 * 16]).unwrap();
        let d_src = src.to_cuda(&stream).unwrap();
        let mut d_dst = Image::<u16, 1>::zeros_cuda(size, &stream).unwrap();
        let kernel = Kernel::new(KernelShape::Box { size: 3 });
        let err = dilate(&d_src, &mut d_dst, &kernel, PaddingMode::Replicate, [0]).unwrap_err();
        assert!(
            matches!(&err, kornia_image::ImageError::Cuda(m) if m.contains("u8")),
            "got {err:?}"
        );
    }

    fn active_taps(kernel: &Kernel) -> usize {
        kernel.data().iter().filter(|&&v| v == 1).count()
    }

    const PADDING_MODES: [PaddingMode; 5] = [
        PaddingMode::Constant,
        PaddingMode::Replicate,
        PaddingMode::Reflect101,
        PaddingMode::Reflect,
        PaddingMode::Wrap,
    ];

    /// A full box on a single-channel image takes the separable path, which
    /// bakes no taps: a box above the tap limit runs on the device and equals
    /// the host in every border mode.
    #[test]
    fn box_above_the_tap_limit_device_equals_host() {
        use crate::cuda::morphology::MORPH_MAX_TAPS;
        let stream = default_stream();
        let box33 = Kernel::new(KernelShape::Box { size: 33 });
        assert!(active_taps(&box33) > MORPH_MAX_TAPS);
        for mode in PADDING_MODES {
            assert_device_equals_host::<1>(71, 53, &box33, mode, [7], &stream);
        }
    }

    /// The largest square ellipse under the tap limit runs on the device and
    /// equals the host; the next size up is refused with the limit's message.
    #[test]
    fn ellipse_at_the_tap_limit() {
        use crate::cuda::morphology::MORPH_MAX_TAPS;
        let stream = default_stream();
        let fits = Kernel::new(KernelShape::Ellipse {
            width: 35,
            height: 35,
        });
        let too_big = Kernel::new(KernelShape::Ellipse {
            width: 36,
            height: 36,
        });
        assert!(active_taps(&fits) <= MORPH_MAX_TAPS);
        assert!(active_taps(&too_big) > MORPH_MAX_TAPS);
        for mode in PADDING_MODES {
            assert_device_equals_host::<1>(71, 53, &fits, mode, [7], &stream);
        }

        let size = ImageSize {
            width: 71,
            height: 53,
        };
        let src = Image::<u8, 1>::new(size, pattern_u8(71 * 53)).unwrap();
        let d_src = src.to_cuda(&stream).unwrap();
        let mut d_dst = Image::<u8, 1>::zeros_cuda(size, &stream).unwrap();
        let err = dilate(&d_src, &mut d_dst, &too_big, PaddingMode::Replicate, [0]).unwrap_err();
        assert!(
            matches!(&err, kornia_image::ImageError::Cuda(m) if m.contains("active taps")),
            "got {err:?}"
        );
    }

    type MorphFn<T, const C: usize> =
        fn(&Image<T, C>, &mut Image<T, C>, &Kernel, PaddingMode, [T; C]) -> Result<(), ImageError>;

    /// Runs `open` and `close` on the host and on the device, with `src` and
    /// `dst` on the given streams, and asserts the outputs are byte-equal.
    fn assert_open_close_device_equals_host<const C: usize>(
        size: ImageSize,
        kernel: &Kernel,
        mode: PaddingMode,
        cval: [u8; C],
        src_stream: &Arc<CudaStream>,
        dst_stream: &Arc<CudaStream>,
    ) {
        let src = Image::<u8, C>::new(size, pattern_u8(size.width * size.height * C)).unwrap();
        let d_src = src.to_cuda(src_stream).unwrap();
        let ops: [(&str, MorphFn<u8, C>); 2] = [("open", open), ("close", close)];
        for (name, op) in ops {
            let mut cpu_dst = Image::<u8, C>::from_size_val(size, 0).unwrap();
            let mut d_dst = Image::<u8, C>::zeros_cuda(size, dst_stream).unwrap();
            op(&src, &mut cpu_dst, kernel, mode, cval).unwrap();
            op(&d_src, &mut d_dst, kernel, mode, cval).unwrap();
            assert_eq!(
                d_dst.to_host_owned().unwrap().as_slice(),
                cpu_dst.as_slice(),
                "{name} {size} C={C} {mode:?}: device must equal host"
            );
        }
    }

    /// `open`/`close` on device images are byte-identical to the host path for
    /// 1 to 4 channels, every border mode, and images smaller than the kernel.
    #[test]
    fn open_close_u8_device_equals_host() {
        let s = default_stream();
        let kernels = [
            Kernel::new(KernelShape::Box { size: 3 }),
            Kernel::new(KernelShape::Cross { size: 5 }),
            // Separable path when C = 1.
            Kernel::new(KernelShape::Box { size: 5 }),
            // Even-sized: the pad = size/2 offsets are asymmetric.
            Kernel::new(KernelShape::Box { size: 4 }),
        ];
        for (width, height) in [(63, 41), (1, 17), (17, 1), (1, 1)] {
            let size = ImageSize { width, height };
            for kernel in &kernels {
                for mode in PADDING_MODES {
                    assert_open_close_device_equals_host::<1>(size, kernel, mode, [7], &s, &s);
                    assert_open_close_device_equals_host::<2>(size, kernel, mode, [7, 9], &s, &s);
                    assert_open_close_device_equals_host::<3>(
                        size,
                        kernel,
                        mode,
                        [7, 200, 128],
                        &s,
                        &s,
                    );
                    assert_open_close_device_equals_host::<4>(
                        size,
                        kernel,
                        mode,
                        [0, 1, 2, 3],
                        &s,
                        &s,
                    );
                }
            }
        }
    }

    /// HD images, with `src` and `dst` on the same stream and on two streams.
    #[test]
    fn open_close_hd_and_two_streams_device_equals_host() {
        let s1 = default_stream();
        let s2 = s1.context().new_stream().unwrap();
        let hd = ImageSize {
            width: 1280,
            height: 720,
        };
        let box3 = Kernel::new(KernelShape::Box { size: 3 });
        let mode = PaddingMode::Reflect101;
        for (src_stream, dst_stream) in [(&s1, &s1), (&s1, &s2), (&s2, &s1)] {
            assert_open_close_device_equals_host::<1>(hd, &box3, mode, [0], src_stream, dst_stream);
            assert_open_close_device_equals_host::<3>(
                hd, &box3, mode, [0; 3], src_stream, dst_stream,
            );
        }
    }

    /// `dilate` and `erode` with more than 4 channels return the typed error
    /// that `open` and `close` return, and leave `dst` unchanged.
    #[test]
    fn dilate_erode_over_four_channels_device_errors() {
        let stream = default_stream();
        let size = ImageSize {
            width: 8,
            height: 6,
        };
        let kernel = Kernel::new(KernelShape::Box { size: 3 });
        let src = Image::<u8, 5>::zeros_cuda(size, &stream).unwrap();
        let before = Image::<u8, 5>::new(size, pattern_u8(8 * 6 * 5)).unwrap();
        let mut dst = before.to_cuda(&stream).unwrap();
        let ops: [(&str, MorphFn<u8, 5>); 2] = [("dilate", dilate), ("erode", erode)];
        for (name, op) in ops {
            let err = op(&src, &mut dst, &kernel, PaddingMode::Replicate, [0; 5]).unwrap_err();
            assert!(
                matches!(&err, ImageError::Cuda(m) if m.contains(name) && m.contains("channels")),
                "{name}: got {err:?}"
            );
            let after = dst.to_host(&stream).unwrap();
            assert_eq!(after.as_slice(), before.as_slice(), "{name}: dst changed");
        }
    }

    /// An empty element gives the error of the host path on a device pair, and
    /// `dst` keeps its content instead of turning zero.
    #[test]
    fn empty_kernel_device_errors_like_host() {
        let stream = default_stream();
        let size = ImageSize {
            width: 8,
            height: 6,
        };
        let src = Image::<u8, 1>::new(size, pattern_u8(8 * 6)).unwrap();
        let before = Image::<u8, 1>::from_size_val(size, 7).unwrap();
        let d_src = src.to_cuda(&stream).unwrap();
        let mut d_dst = before.to_cuda(&stream).unwrap();
        let ops: [(&str, MorphFn<u8, 1>); 4] = [
            ("dilate", dilate),
            ("erode", erode),
            ("open", open),
            ("close", close),
        ];
        for shape in [
            KernelShape::Box { size: 0 },
            KernelShape::Cross { size: 0 },
            KernelShape::Ellipse {
                width: 0,
                height: 0,
            },
        ] {
            let kernel = Kernel::new(shape);
            for (name, op) in ops {
                let err = op(&d_src, &mut d_dst, &kernel, PaddingMode::Constant, [9]).unwrap_err();
                assert!(
                    matches!(err, ImageError::InvalidKernelLength(0, 0)),
                    "{name}: got {err:?}"
                );
                let after = d_dst.to_host(&stream).unwrap();
                assert_eq!(after.as_slice(), before.as_slice(), "{name}: dst changed");
            }
        }
    }

    /// Unsupported `open`/`close` calls return a typed error: a host/device
    /// pair in either order, a non-u8 device pair, mismatched sizes, more than
    /// 4 channels, and an element above the tap limit.
    #[test]
    fn open_close_unsupported_device_calls_error() {
        let stream = default_stream();
        let size = ImageSize {
            width: 8,
            height: 6,
        };
        let other = ImageSize {
            width: 6,
            height: 8,
        };
        let kernel = Kernel::new(KernelShape::Box { size: 3 });
        let mode = PaddingMode::Replicate;

        let mut h8 = Image::<u8, 1>::from_size_val(size, 1).unwrap();
        let mut d8 = Image::<u8, 1>::zeros_cuda(size, &stream).unwrap();
        let mut d8_other = Image::<u8, 1>::zeros_cuda(other, &stream).unwrap();
        let ops: [(&str, MorphFn<u8, 1>); 2] = [("open", open), ("close", close)];
        for (name, op) in ops {
            let err = op(&h8, &mut d8, &kernel, mode, [0]).unwrap_err();
            assert!(
                matches!(err, ImageError::MixedResidency),
                "{name}: got {err:?}"
            );
            let err = op(&d8, &mut h8, &kernel, mode, [0]).unwrap_err();
            assert!(
                matches!(err, ImageError::MixedResidency),
                "{name}: got {err:?}"
            );
            let err = op(&d8, &mut d8_other, &kernel, mode, [0]).unwrap_err();
            assert!(
                matches!(err, ImageError::InvalidImageSize(6, 8, 8, 6)),
                "{name}: got {err:?}"
            );
        }

        let too_big = Kernel::new(KernelShape::Ellipse {
            width: 36,
            height: 36,
        });
        let mut d8_dst = Image::<u8, 1>::zeros_cuda(size, &stream).unwrap();
        for (name, op) in ops {
            let err = op(&d8, &mut d8_dst, &too_big, mode, [0]).unwrap_err();
            assert!(
                matches!(&err, ImageError::Cuda(m) if m.contains("active taps")),
                "{name}: got {err:?}"
            );
        }

        let c5_src = Image::<u8, 5>::zeros_cuda(size, &stream).unwrap();
        let mut c5_dst = Image::<u8, 5>::zeros_cuda(size, &stream).unwrap();
        let ops: [(&str, MorphFn<u8, 5>); 2] = [("open", open), ("close", close)];
        for (name, op) in ops {
            let err = op(&c5_src, &mut c5_dst, &kernel, mode, [0; 5]).unwrap_err();
            assert!(
                matches!(&err, ImageError::Cuda(m) if m.contains(name) && m.contains("channels")),
                "{name}: got {err:?}"
            );
        }

        let d16_src = Image::<u16, 1>::zeros_cuda(size, &stream).unwrap();
        let mut d16_dst = Image::<u16, 1>::zeros_cuda(size, &stream).unwrap();
        let ops: [(&str, MorphFn<u16, 1>); 2] = [("open", open), ("close", close)];
        for (name, op) in ops {
            let err = op(&d16_src, &mut d16_dst, &kernel, mode, [0]).unwrap_err();
            assert!(
                matches!(&err, ImageError::Cuda(m) if m.contains(name) && m.contains("u8")),
                "{name}: got {err:?}"
            );
        }
    }
}
