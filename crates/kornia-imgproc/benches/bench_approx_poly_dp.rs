//! Same inputs and expected vertices as examples/bench_opencv_approx_poly_dp.py.

use criterion::{criterion_group, criterion_main, Criterion};
use kornia_imgproc::{approx_poly_dp::approx_poly_dp, contours::Contour};
use std::hint::black_box;

/// Time complete calls, including allocation and release of each output contour.
fn measure(name: &str, run: impl Fn() -> Contour) {
    const CALLS: usize = 50;
    for _ in 0..10 {
        black_box(run());
    }
    let mut times = [0.0; 3];
    for time in &mut times {
        let start = std::time::Instant::now();
        for _ in 0..CALLS {
            black_box(run());
        }
        *time = start.elapsed().as_secs_f64() * 1e6 / CALLS as f64;
    }
    times.sort_by(f64::total_cmp);
    println!("{name}: best {:.3} us, median {:.3} us", times[0], times[1]);
}

/// Verify each contour, then run Criterion or match the Python runner's fixed rounds.
fn bench_approx_poly_dp(c: &mut Criterion) {
    let mut group = c.benchmark_group("approx_poly_dp");
    let matched = std::env::var_os("KORNIA_MATCH_OPENCV").is_some();
    let mut bench = |name: &str, points: &[[i32; 2]], epsilon, closed| {
        let id = format!("{name}/{}", points.len());
        let run = || approx_poly_dp(black_box(points), epsilon, closed).unwrap();
        if matched {
            measure(&id, run);
        } else {
            group.bench_function(id, |b| b.iter(run));
        }
    };
    for side in [125, 12_500] {
        let q = side / 4;
        let mut points = Vec::new();
        points.extend((0..side).map(|i| [i, i / 4]));
        points.extend((0..side).map(|i| [side - i / 4, q + i]));
        points.extend((0..side).map(|i| [side - q - i, side + q - i / 4]));
        points.extend((0..side).map(|i| [-q + i / 4, side - i]));
        assert_eq!(
            approx_poly_dp(&points, 1.0, true).unwrap(),
            [[0, 0], [side, q], [side - q, side + q], [-q, side]]
        );
        bench("square", &points, 1.0, true);
    }

    // Each split peels off one edge, forcing a quadratic number of comparisons.
    let zigzag: Vec<_> = (0..2048).map(|i| [i, 4 * (i % 2)]).collect();
    assert_eq!(approx_poly_dp(&zigzag, 0.5, false).unwrap(), zigzag);
    bench("zigzag", &zigzag, 0.5, false);
}

criterion_group!(benches, bench_approx_poly_dp);
criterion_main!(benches);
