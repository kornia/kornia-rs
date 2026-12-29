//! Same inputs and expected vertices as examples/bench_opencv_approx_poly_dp.py.

use criterion::{criterion_group, criterion_main, Criterion};
use kornia_imgproc::approx_poly_dp::approx_poly_dp;
use std::hint::black_box;

fn bench_approx_poly_dp(c: &mut Criterion) {
    let mut group = c.benchmark_group("approx_poly_dp");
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
        group.bench_function(format!("square/{}", points.len()), |b| {
            b.iter(|| approx_poly_dp(black_box(&points), 1.0, true).unwrap())
        });
    }

    // Each split peels off one edge, forcing a quadratic number of comparisons.
    let zigzag: Vec<_> = (0..2048).map(|i| [i, 4 * (i % 2)]).collect();
    assert_eq!(approx_poly_dp(&zigzag, 0.5, false).unwrap(), zigzag);
    group.bench_function("zigzag/2048", |b| {
        b.iter(|| approx_poly_dp(black_box(&zigzag), 0.5, false).unwrap())
    });
}

criterion_group!(benches, bench_approx_poly_dp);
criterion_main!(benches);
