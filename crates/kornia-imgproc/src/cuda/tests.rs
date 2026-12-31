use cudarc::driver::CudaContext;

use super::color::{
    hsv_hls::launch_hsv_from_rgb_f32, misc::launch_sepia_from_rgb_f32, test_utils::pattern_f32,
};
use super::histogram::launch_apply_lut_u8;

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
