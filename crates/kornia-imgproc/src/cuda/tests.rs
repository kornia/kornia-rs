use std::error::Error;
use std::fmt::Debug;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits};

use super::color::{
    hsv_hls::launch_hsv_from_rgb_f32,
    misc::launch_sepia_from_rgb_f32,
    test_utils::{pattern_f32, pattern_u8},
};
use super::fusion::{FusedPipeline, Normalize, ReadU8RgbBilinear, WriteChwF32};
use super::histogram::launch_apply_lut_u8;
use super::{depth, filter, median, pyramid, resize_u8, warp_affine_u8, warp_perspective_u8};

/// Callers match `Compile` for a missing kernel and `Cuda` for the driver.
#[test]
fn device_errors_are_not_compile_errors() {
    use super::color::{kernel_cache_err as color, CudaColorError};
    use kornia_tensor::kernel_cache::KernelCacheError;

    let init = KernelCacheError::Init("no compiler".into());
    assert!(matches!(color(init), CudaColorError::Compile(_)));
    let count = KernelCacheError::DeviceCount("no driver".into());
    assert!(matches!(color(count), CudaColorError::Cuda(_)));
    let unknown = KernelCacheError::UnknownDevice(1);
    assert!(matches!(color(unknown), CudaColorError::Cuda(_)));
}

/// One launcher per kernel cache helper gives on a second device what it
/// gave on the first: `get_kernel_cached`, `color::get_kernel` and
/// `color::get_kernel_suite`.
#[test]
fn cached_kernels_are_per_device() {
    if CudaContext::device_count().unwrap() < 2 {
        eprintln!("skipped: needs two CUDA devices");
        return;
    }
    const N: usize = 1000;
    let gray: Vec<u8> = (0..N).map(|i| i as u8).collect();
    let lut: Vec<u8> = (0..=255).rev().collect();
    let rgb = pattern_f32(3 * N);

    let run = |ordinal| {
        let ctx = CudaContext::new(ordinal).unwrap();
        let stream = ctx.default_stream();
        let (src, table) = (
            stream.clone_htod(&gray).unwrap(),
            stream.clone_htod(&lut).unwrap(),
        );
        let mut mapped = stream.alloc_zeros::<u8>(N).unwrap();
        launch_apply_lut_u8(&ctx, &stream, &src, &mut mapped, &table, N).unwrap();

        let src = stream.clone_htod(&rgb).unwrap();
        let mut sepia = stream.alloc_zeros::<f32>(3 * N).unwrap();
        launch_sepia_from_rgb_f32(&stream, &src, &mut sepia, N).unwrap();
        let mut hsv = stream.alloc_zeros::<f32>(3 * N).unwrap();
        launch_hsv_from_rgb_f32(&stream, &src, &mut hsv, N).unwrap();

        (
            stream.clone_dtoh(&mapped).unwrap(),
            stream.clone_dtoh(&sepia).unwrap(),
            stream.clone_dtoh(&hsv).unwrap(),
        )
    };

    let first = run(0);
    let expected: Vec<u8> = gray.iter().map(|&v| 255 - v).collect();
    assert_eq!(first.0, expected);
    assert_eq!(run(1), first);
}

/// The values that `launch` writes to a buffer of `len` elements, as text.
fn written<T, E: Into<Box<dyn Error>>>(
    stream: &Arc<CudaStream>,
    len: usize,
    launch: impl FnOnce(&mut CudaSlice<T>) -> Result<(), E>,
) -> Result<String, Box<dyn Error>>
where
    T: DeviceRepr + ValidAsZeroBits + Default + Clone + Debug,
{
    let mut dst = stream.alloc_zeros::<T>(len)?;
    launch(&mut dst).map_err(Into::into)?;
    Ok(format!("{:?}", stream.clone_dtoh(&dst)?))
}

/// For each kernel map named here, one launcher gives on a second device what
/// it gave on the first. So do the exact-2x resizes, which the test above
/// leaves out. All cases run before the test fails.
#[test]
fn keyed_kernels_are_per_device() {
    type Case = fn(&Arc<CudaContext>, &Arc<CudaStream>) -> Result<String, Box<dyn Error>>;

    if CudaContext::device_count().unwrap() < 2 {
        eprintln!("skipped: needs two CUDA devices");
        return;
    }
    // The source is an 8x8 RGB image; the tables and matrices map it to itself.
    const N: usize = 3 * 8 * 8;
    let cases: [(&str, Case); 12] = [
        ("depth", |ctx, s| {
            let src = s.clone_htod(&pattern_f32(64))?;
            let mask = s.alloc_zeros::<u8>(64)?;
            written(s, 64, |dst| {
                depth::launch_remove_flagged::<f32>(ctx, s, &src, &mask, dst, 8, 8)
            })
        }),
        ("filter", |ctx, s| {
            let src = s.clone_htod(&pattern_f32(N))?;
            written(s, N, |dst| {
                filter::launch_gradient_magnitude_f32(ctx, s, &src, &src, dst, N)
            })
        }),
        ("fusion", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            let read = ReadU8RgbBilinear {
                src_w: 8,
                src_h: 8,
                dst_w: 8,
                dst_h: 8,
            };
            let norm = Normalize {
                scale: [0.5; 3],
                bias: [1.0; 3],
            };
            let pipeline = FusedPipeline::build(ctx, &[&read, &norm, &WriteChwF32], 8, 8)?;
            written(s, N, |dst| pipeline.launch(s, &src, dst))
        }),
        ("median", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            written(s, N, |dst| {
                median::launch_median_u8(ctx, s, &src, dst, 8, 8, 3, 3)
            })
        }),
        ("pyramid", |ctx, s| {
            let src = s.clone_htod(&pattern_f32(N))?;
            written(s, N / 4, |dst| {
                pyramid::launch_pyrdown_f32(ctx, s, &src, dst, 8, 8, 4, 4, 3)
            })
        }),
        ("resize_u8 nearest", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            let map = s.clone_htod(&[0, 1, 2, 3, 4, 5, 6, 7])?;
            written(s, N, |dst| {
                resize_u8::launch_resize_u8_nearest_cuda(
                    ctx, s, &src, dst, 8, 8, 8, 8, 3, &map, &map, None,
                )
            })
        }),
        ("resize_u8 bilinear", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            let ofs = s.clone_htod(&[0, 1, 2, 3, 4, 5, 6, 6])?;
            let weight = s.clone_htod(&[0, 0, 0, 0, 0, 0, 0, 1 << 14])?;
            written(s, N, |dst| {
                resize_u8::launch_resize_u8_bilinear_cuda(
                    ctx, s, &src, dst, 8, 8, 8, 8, 3, &ofs, &weight, &ofs, &weight, None,
                )
            })
        }),
        ("resize_u8 separable", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            let xsrc = s.clone_htod(&[0, 1, 2, 3, 4, 5, 6, 7])?;
            let yofs = s.clone_htod(&[0, 1, 2, 3, 4, 5, 6, 7])?;
            let one = s.clone_htod(&[1 << 14; 8])?;
            written(s, N, |dst| {
                resize_u8::launch_resize_u8_separable_cuda(
                    ctx, s, &src, dst, 8, 8, 8, 8, 3, &xsrc, &one, 1, &yofs, &one, 1, None,
                )
            })
        }),
        ("resize_u8 pyrdown2x", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            written(s, N / 4, |dst| {
                resize_u8::launch_resize_u8_pyrdown2x_rgb_cuda(ctx, s, &src, dst, 4, 4, None)
            })
        }),
        ("resize_u8 pyrup2x", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            written(s, N * 4, |dst| {
                resize_u8::launch_resize_u8_pyrup2x_rgb_cuda(ctx, s, &src, dst, 8, 8, None)
            })
        }),
        // 2 channels: 1, 3 and 4 run on cuda-oxide.
        ("warp_affine_u8", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(128))?;
            let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            written(s, 128, |dst| {
                warp_affine_u8::launch_warp_affine_u8_bilinear_cuda(
                    ctx, s, &src, dst, &m, 8, 8, 8, 8, 2, None,
                )
            })
        }),
        ("warp_perspective_u8", |ctx, s| {
            let src = s.clone_htod(&pattern_u8(N))?;
            let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            written(s, N, |dst| {
                warp_perspective_u8::launch_warp_perspective_u8_bilinear_cuda(
                    ctx, s, &src, dst, &m, 8, 8, 8, 8, 3, None,
                )
            })
        }),
    ];

    let devices = [0, 1].map(|ordinal| {
        let ctx = CudaContext::new(ordinal).unwrap();
        let stream = ctx.default_stream();
        (ctx, stream)
    });
    let run = |case: Case, ordinal: usize| case(&devices[ordinal].0, &devices[ordinal].1);
    let mut mixed = Vec::new();
    for (name, case) in cases {
        // A mixed kernel can break the first device too, so no unwrap here.
        match (run(case, 0), run(case, 1)) {
            (Ok(first), Ok(second)) if first == second => {}
            (Ok(_), Ok(_)) => mixed.push(format!("{name}: other values")),
            (Err(e), _) | (_, Err(e)) => mixed.push(format!("{name}: {e}")),
        }
    }
    assert!(mixed.is_empty(), "{mixed:#?}");
}
