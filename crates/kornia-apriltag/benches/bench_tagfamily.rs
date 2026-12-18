use criterion::{criterion_group, criterion_main, Criterion};
use kornia_apriltag::{family::TagFamilyKind, AprilTagDecoder, DecodeTagsConfig};
use kornia_image::ImageSize;

const IMG_SIZE: ImageSize = ImageSize {
    width: 799,
    height: 533,
};

/// Measures decoder construction for each family shared with the reference bindings.
fn bench_tagfamily(c: &mut Criterion) {
    macro_rules! bench_family {
        ($kind:ident, $reference:ident) => {{
            let mut group = c.benchmark_group(stringify!($kind));
            group.bench_function("kornia-apriltag", |b| {
                b.iter(|| {
                    let config = DecodeTagsConfig::new(vec![TagFamilyKind::$kind]).unwrap();
                    std::hint::black_box(AprilTagDecoder::new(config, IMG_SIZE).unwrap());
                });
            });

            #[cfg(not(windows))]
            group.bench_function("apriltag-c", |b| {
                const BITS_CORRECTED: usize = 2;
                b.iter(|| {
                    std::hint::black_box(
                        apriltag::DetectorBuilder::new()
                            .add_family_bits(apriltag::Family::$reference(), BITS_CORRECTED)
                            .build()
                            .unwrap(),
                    );
                });
            });
        }};
    }

    // Tag36H10 has no corresponding constructor in the reference bindings.
    bench_family!(Tag16H5, tag_16h5);
    bench_family!(Tag36H11, tag_36h11);
    bench_family!(Tag25H9, tag_25h9);
    bench_family!(TagCircle21H7, tag_circle_21h7);
    bench_family!(TagCircle49H12, tag_circle_49h12);
    bench_family!(TagCustom48H12, tag_custom_48h12);
    bench_family!(TagStandard41H12, tag_standard_41h12);
    bench_family!(TagStandard52H13, tag_standard_52h13);
}

criterion_group!(benches, bench_tagfamily);
criterion_main!(benches);
