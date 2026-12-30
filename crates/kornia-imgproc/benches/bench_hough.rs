//! `hough_lines` (buffers allocated per call) and `HoughLinesExecutor` (buffers
//! kept) on the Canny edges of a synthetic scene, CPU, on one thread and on all
//! threads.
//!
//! `bench_hough_baselines.py` builds the same scene and edge map and times
//! `cv2.HoughLines` on it.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::{
    canny::canny,
    hough::{hough_lines, hough_segments, HoughLinesExecutor, HoughSegmentParams},
};

const SIZES: [(usize, usize); 3] = [(160, 120), (640, 480), (1920, 1080)];

/// Multiplicative hash of the pixel index: same data as the baseline script.
fn hash(i: usize) -> u64 {
    (i as u64).wrapping_mul(2_654_435_761)
}

/// Gray background with mild noise, a 4x3 grid of brighter rectangles and a
/// dark diagonal band: straight edges plus texture, like a man-made scene.
fn scene(w: usize, h: usize) -> Vec<u8> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let noise = ((hash(i) >> 24) & 15) as u8;
            let in_rect = (x % (w / 4)) > w / 16 && (y % (h / 3)) > h / 12;
            let in_band = (x * h).abs_diff(y * w) < 4 * w;
            let base = if in_band {
                40
            } else if in_rect {
                170
            } else {
                100
            };
            base + noise
        })
        .collect()
}

fn bench_hough(c: &mut Criterion) {
    let mut group = c.benchmark_group("Hough");
    let all = rayon::current_num_threads();
    for (w, h) in SIZES {
        let size = ImageSize {
            width: w,
            height: h,
        };
        let src = Image::<u8, 1>::new(size, scene(w, h)).unwrap();
        let mut edges = Image::<u8, 1>::from_size_val(size, 0).unwrap();
        canny(&src, &mut edges, 50.0, 150.0, false).unwrap();
        let threshold = (w.min(h) / 4) as u32;
        let theta = std::f32::consts::PI / 180.0;
        let mut lines = Vec::new();
        let id = format!("{w}x{h}");
        let params = HoughSegmentParams {
            rho_step: 1.0,
            theta_step: theta,
            threshold,
            min_length: threshold as f32,
            max_gap: 2,
            seed: 42,
        };
        let mut segments = Vec::new();
        let mut detect = || {
            hough_segments(std::hint::black_box(&edges), &params, &mut segments).unwrap();
            std::hint::black_box(&segments);
        };
        if std::env::var("HOUGH_REPEAT").as_deref() == Ok("1") {
            assert_eq!(all, 1, "set RAYON_NUM_THREADS=1");
            const CALLS: u32 = 50;
            let mut means = [0.0; 3];
            for mean in &mut means {
                for _ in 0..10 {
                    detect();
                }
                let start = std::time::Instant::now();
                for _ in 0..CALLS {
                    detect();
                }
                *mean = start.elapsed().as_secs_f64() * 1e6 / f64::from(CALLS);
            }
            println!("{id} ({} segments) µs/call {means:.2?}", segments.len());
            means.sort_unstable_by(f64::total_cmp);
            println!("best {:.2} µs, median {:.2} µs", means[0], means[1]);
            continue;
        }
        group.bench_function(BenchmarkId::new("segments_1t", &id), |b| {
            b.iter(&mut detect)
        });
        // One pass when rayon has a single thread (e.g. `RAYON_NUM_THREADS=1`).
        let counts = if all > 1 { vec![1, all] } else { vec![1] };
        for threads in counts {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            group.bench_function(
                BenchmarkId::new(format!("hough_lines_{threads}t"), &id),
                |b| {
                    b.iter(|| {
                        pool.install(|| {
                            hough_lines(
                                std::hint::black_box(&edges),
                                1.0,
                                theta,
                                threshold,
                                0.0,
                                std::f64::consts::PI,
                                &mut lines,
                            )
                        })
                        .unwrap();
                        std::hint::black_box(&lines);
                    })
                },
            );
            let mut executor = HoughLinesExecutor::new();
            group.bench_function(BenchmarkId::new(format!("executor_{threads}t"), &id), |b| {
                b.iter(|| {
                    pool.install(|| {
                        executor.hough_lines(
                            std::hint::black_box(&edges),
                            1.0,
                            theta,
                            threshold,
                            0.0,
                            std::f64::consts::PI,
                            &mut lines,
                        )
                    })
                    .unwrap();
                    std::hint::black_box(&lines);
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_hough);
criterion_main!(benches);
