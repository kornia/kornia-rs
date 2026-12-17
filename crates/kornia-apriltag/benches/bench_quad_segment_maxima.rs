use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_apriltag::quad::QuadSegmentMaximaBench;

fn bench_quad_segment_maxima(c: &mut Criterion) {
    let mut group = c.benchmark_group("quad_segment_maxima_ws");
    for &side_px in &[125usize, 250, 500] {
        let mut ws = QuadSegmentMaximaBench::try_new(side_px).unwrap();
        let indices = ws
            .run()
            .expect("synthetic square cluster must produce four quad maxima");
        assert_ne!(indices[0], indices[1]);

        group.bench_function(BenchmarkId::from_parameter(ws.cluster_len()), |b| {
            b.iter(|| std::hint::black_box(ws.run()));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_quad_segment_maxima);
criterion_main!(benches);
