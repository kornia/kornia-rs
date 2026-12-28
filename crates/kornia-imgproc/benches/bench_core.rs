use criterion::{criterion_group, criterion_main, Criterion};
use kornia_image::Image;
use kornia_imgproc::core::hconcat;
use std::hint::black_box;

/// Copy the same number of RGB pixels with two different split points.
fn bench_hconcat(c: &mut Criterion) {
    for (name, split) in [("equal", 640), ("unequal", 800)] {
        let left = Image::<u8, 3>::from_size_val([split, 720].into(), 1).unwrap();
        let right = Image::from_size_val([1280 - split, 720].into(), 2).unwrap();
        let mut dst = Image::from_size_val([1280, 720].into(), 0).unwrap();
        c.bench_function(&format!("hconcat/rgb_1280x720/{name}"), |b| {
            b.iter(|| hconcat(vec![&left, &right], black_box(&mut dst)).unwrap())
        });
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::{sys, sys::CUevent_flags, CudaContext, DriverError};
            use std::time::Duration;

            // SAFETY: Probe the system CUDA driver before cudarc loads its symbols.
            if !unsafe { sys::is_culib_present() } {
                continue;
            }
            match CudaContext::device_count() {
                Ok(0) | Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) => continue,
                Ok(_) => {}
                Err(e) => panic!("CUDA device query failed: {e}"),
            }
            let ctx = CudaContext::new(0).unwrap();
            let stream = ctx.new_stream().unwrap();
            let a = left.to_cuda(&stream).unwrap();
            let b = right.to_cuda(&stream).unwrap();
            let mut out = Image::zeros_cuda(dst.size(), &stream).unwrap();
            hconcat(vec![&left, &right], &mut dst).unwrap();
            hconcat(vec![&a, &b], &mut out).unwrap();
            assert_eq!(out.to_host_owned().unwrap().as_slice(), dst.as_slice());

            // Time the queued copies on their stream, excluding uploads and readback.
            let event = || {
                ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                    .unwrap()
            };
            let start = event();
            let end = event();
            c.bench_function(&format!("hconcat/cuda_rgb_1280x720/{name}"), |bencher| {
                bencher.iter_custom(|iters| {
                    start.record(&stream).unwrap();
                    for _ in 0..iters {
                        hconcat(vec![&a, &b], &mut out).unwrap();
                    }
                    end.record(&stream).unwrap();
                    Duration::from_secs_f64(f64::from(start.elapsed_ms(&end).unwrap()) / 1000.0)
                });
            });
        }
    }
}

criterion_group!(benches, bench_hconcat);
criterion_main!(benches);
