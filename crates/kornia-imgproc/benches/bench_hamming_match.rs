use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_imgproc::features::{match_descriptors, match_smnn};

fn descriptors(count: usize, mut seed: u64) -> Vec<[u8; 32]> {
    (0..count)
        .map(|_| {
            let mut descriptor = [0; 32];
            for byte in &mut descriptor {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *byte = seed as u8;
            }
            descriptor
        })
        .collect()
}

fn bench_hamming_match(c: &mut Criterion) {
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut group = c.benchmark_group(format!("hamming_match/{threads}_threads"));
        for count in [512, 1024, 4096] {
            let queries = descriptors(count, 0x1234_5678);
            let candidates = descriptors(count, 0x9876_5432);
            group.bench_with_input(BenchmarkId::new("match_smnn", count), &count, |b, _| {
                b.iter(|| {
                    pool.install(|| {
                        std::hint::black_box(match_smnn(
                            std::hint::black_box(&queries),
                            std::hint::black_box(&candidates),
                            0.95,
                        ))
                    })
                });
            });
            for (direction, cross_check, max_ratio) in [
                ("forward", false, None),
                ("forward_ratio", false, Some(0.9)),
                ("mutual", true, None),
                ("mutual_ratio", true, Some(0.9)),
            ] {
                group.bench_with_input(BenchmarkId::new(direction, count), &count, |b, _| {
                    b.iter(|| {
                        pool.install(|| {
                            std::hint::black_box(match_descriptors(
                                std::hint::black_box(&queries),
                                std::hint::black_box(&candidates),
                                None,
                                cross_check,
                                max_ratio,
                            ))
                        })
                    });
                });
            }
        }
        group.finish();
    }
}

/// Whole calls on descriptors that are on the GPU: kernels, download and filters.
#[cfg(feature = "cuda")]
fn bench_hamming_match_cuda(c: &mut Criterion) {
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut group = c.benchmark_group("hamming_match/cuda");
    for count in [512, 1024, 4096, 16384] {
        let upload = |seed| stream.clone_htod(&descriptors(count, seed)).unwrap();
        let (queries, candidates) = (upload(0x1234_5678), upload(0x9876_5432));
        let (queries, candidates) = (queries.as_view(), candidates.as_view());
        let mut matcher =
            kornia_imgproc::cuda::hamming::HammingMatcher::new(&stream, count).unwrap();
        for (direction, mutual, ratio) in
            [("forward", false, None), ("mutual_ratio", true, Some(0.9))]
        {
            group.bench_function(BenchmarkId::new(direction, count), |b| {
                let mut run = |(a, b)| matcher.match_descriptors(a, b, None, mutual, ratio);
                b.iter(|| run(std::hint::black_box((&queries, &candidates))))
            });
        }
    }
    group.finish();
}

#[cfg(feature = "cuda")]
criterion_group!(benches, bench_hamming_match, bench_hamming_match_cuda);
#[cfg(not(feature = "cuda"))]
criterion_group!(benches, bench_hamming_match);
criterion_main!(benches);
