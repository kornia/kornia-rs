use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::camera::PinholeCamera;
use kornia_apriltag::{
    decoder::Detection,
    family::TagFamilyKind,
    segmentation::{find_connected_components, find_gradient_clusters_cached},
    threshold::{adaptive_threshold, TileMinMax},
    union_find::UnionFind,
    utils::Pixel,
    AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::Image;
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;
use std::path::PathBuf;

/// Measures Tag36H11 decoding on a photograph after reporting per-stage timings.
fn bench_decoding(c: &mut Criterion) {
    let img_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/apriltags_tag36h11.jpg");

    // Kornia
    let img = read_image_jpeg_rgb8(img_path).unwrap();
    let mut gray_img = Image::from_size_val(img.size(), 0).unwrap();
    gray_from_rgb_u8(&img, &mut gray_img).unwrap();

    let kornia_detector_config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11]).unwrap();
    let mut kornia_detector =
        AprilTagDecoder::new(kornia_detector_config, gray_img.size()).unwrap();

    // One-shot stage breakdown before the criterion loops.
    {
        let mut total_us = [0u64; 6];
        const WARMUP: usize = 20;
        for _ in 0..WARMUP {
            let _ = kornia_detector.decode_timed(&gray_img).unwrap();
            kornia_detector.clear();
        }
        const SAMPLES: usize = 50;
        for _ in 0..SAMPLES {
            let (_, us) = kornia_detector.decode_timed(&gray_img).unwrap();
            kornia_detector.clear();
            for i in 0..6 {
                total_us[i] += us[i];
            }
        }
        eprintln!(
            "stages (avg µs over {} samples): decimate={} threshold={} conn_comp={} clusters={} fit_quads={} decode={}  total={}",
            SAMPLES,
            total_us[0] / SAMPLES as u64,
            total_us[1] / SAMPLES as u64,
            total_us[2] / SAMPLES as u64,
            total_us[3] / SAMPLES as u64,
            total_us[4] / SAMPLES as u64,
            total_us[5] / SAMPLES as u64,
            total_us.iter().sum::<u64>() / SAMPLES as u64,
        );
    }

    c.bench_function("kornia-apriltag", |b| {
        b.iter(|| {
            std::hint::black_box(kornia_detector.decode(&gray_img).unwrap());
            kornia_detector.clear();
        });
    });

    let board_config = DecodeTagsConfig::kalibr_april_grid().unwrap();
    let mut board_detector = AprilTagDecoder::new(board_config, gray_img.size()).unwrap();
    c.bench_function("kornia-apriltag/kalibr_april_grid", |b| {
        b.iter(|| {
            std::hint::black_box(board_detector.decode(&gray_img).unwrap());
            board_detector.clear();
        });
    });

    bench_estimate_pose(c, &kornia_detector.decode(&gray_img).unwrap()[0]);
    bench_cached_clusters(c, &gray_img);

    #[cfg(not(windows))]
    bench_references(c, &img, &gray_img);
}

/// Measures the pose of one tag of the photograph, with an assumed focal length.
fn bench_estimate_pose(c: &mut Criterion, detection: &Detection) {
    let camera = PinholeCamera {
        fx: 800.0,
        fy: 800.0,
        cx: 399.5,
        cy: 266.5,
        ..PinholeCamera::IDENTITY
    };
    c.bench_function("estimate_pose", |b| {
        b.iter(|| std::hint::black_box(detection).estimate_pose(&camera, 0.162, 50));
    });
}

/// Measures the public `find_gradient_clusters_cached`, which the decoder does not use, on the
/// photograph and on a grid of dark squares of the same size, which has far more clusters.
fn bench_cached_clusters(c: &mut Criterion, photo: &Image<u8, 1>) {
    let (width, n_pixels) = (photo.width(), photo.as_slice().len());
    let is_dark = |i: usize| i % width % 16 < 12 && i / width % 16 < 12;
    let squares = (0..n_pixels)
        .map(|i| if is_dark(i) { 20 } else { 230 })
        .collect();
    let squares = Image::new(photo.size(), squares).unwrap();

    for (name, img) in [("photo", photo), ("squares", &squares)] {
        let mut bin = Image::from_size_val(img.size(), Pixel::Skip).unwrap();
        let mut tile_min_max = TileMinMax::new(img.size(), 4);
        adaptive_threshold(img, &mut bin, &mut tile_min_max, 5).unwrap();
        let mut components = UnionFind::new(n_pixels);
        find_connected_components(&bin, &mut components).unwrap();

        c.bench_function(&format!("find_gradient_clusters_cached/{name}"), |b| {
            b.iter(|| std::hint::black_box(find_gradient_clusters_cached(&bin, &mut components)));
        });
    }
}

/// Runs the reference detectors with image conversion outside the timed loops.
#[cfg(not(windows))]
fn bench_references(c: &mut Criterion, img: &Image<u8, 3>, gray_img: &Image<u8, 1>) {
    let mut apriltag_c_img =
        apriltag::Image::zeros_with_stride(gray_img.width(), gray_img.height(), gray_img.width())
            .unwrap();
    apriltag_c_img
        .as_slice_mut()
        .copy_from_slice(gray_img.as_slice());

    let mut apriltag_c_detector = apriltag::DetectorBuilder::new()
        .add_family_bits(apriltag::Family::tag_36h11(), 2)
        .build()
        .unwrap();
    apriltag_c_detector.set_decimation(2.0);

    c.bench_function("apriltag-c", |b| {
        b.iter(|| std::hint::black_box(apriltag_c_detector.detect(&apriltag_c_img)));
    });

    let aprilgrid_img: image::DynamicImage =
        image::GrayImage::from_vec(img.width() as u32, img.height() as u32, img.to_vec())
            .unwrap()
            .into();
    let aprilgrid_detector =
        aprilgrid::detector::TagDetector::new(&aprilgrid::TagFamily::T36H11, None);

    c.bench_function("aprilgrid-rs", |b| {
        b.iter(|| std::hint::black_box(aprilgrid_detector.detect(&aprilgrid_img)));
    });
}

criterion_group!(benches, bench_decoding);
criterion_main!(benches);
