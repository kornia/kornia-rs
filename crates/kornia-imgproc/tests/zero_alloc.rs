//! Steady-state calls of the frontend kernels make no heap allocation.
//!
//! A counting global allocator for this test binary only; everything runs in
//! one `#[test]` so no other test allocates concurrently.

use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{
    corner_sub_pix, good_features_to_track, sift_detect_and_compute_into, FirstOctave,
    GoodFeaturesParams, GoodFeaturesScratch, OrbCvDetector, OrbCvScratch, OrbDetector, OrbFeatures,
    OrbScratch, SiftConfig, SiftKeypoint, SiftOutput, SiftWorkspace, DESCR_LEN,
};
use kornia_imgproc::filter::scharr_spatial_gradient_separable_f32;
use kornia_imgproc::interpolation::{remap_u8_table, RemapQuantisation, RemapTable};
use kornia_imgproc::optical_flow_pyr_lk::{
    extract_template, track_template, LkFrame, LkPyramidU8, LkTemplate,
};
use kornia_imgproc::pyramid::{pyrdown_separable_f32, pyrdown_u8};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Heap allocations made by the second call of `f` (the first warms up).
fn steady_allocs(mut f: impl FnMut()) -> usize {
    f();
    let before = ALLOCS.load(Ordering::Relaxed);
    f();
    ALLOCS.load(Ordering::Relaxed) - before
}

fn lcg(n: usize) -> Vec<u8> {
    let mut x = 7u64;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect()
}

#[test]
fn frontend_kernels_do_not_allocate_in_steady_state() -> Result<(), Box<dyn std::error::Error>> {
    let size = ImageSize {
        width: 752,
        height: 480,
    };
    let half = ImageSize {
        width: 376,
        height: 240,
    };
    let src_u8 = Image::<u8, 1>::new(size, lcg(size.width * size.height))?;
    let src_f32 = Image::<f32, 1>::new(
        size,
        src_u8.as_slice().iter().map(|&v| f32::from(v)).collect(),
    )?;
    let mut half_u8 = Image::<u8, 1>::from_size_val(half, 0)?;
    let mut half_f32 = Image::<f32, 1>::from_size_val(half, 0.0)?;
    let mut dx = Image::<f32, 1>::from_size_val(size, 0.0)?;
    let mut dy = Image::<f32, 1>::from_size_val(size, 0.0)?;

    let n = steady_allocs(|| pyrdown_u8(&src_u8, &mut half_u8).unwrap());
    assert_eq!(n, 0, "pyrdown_u8");
    let n = steady_allocs(|| pyrdown_separable_f32(&src_f32, &mut half_f32).unwrap());
    assert_eq!(n, 0, "pyrdown_separable_f32");
    let n = steady_allocs(|| {
        scharr_spatial_gradient_separable_f32(&src_f32, &mut dx, &mut dy).unwrap()
    });
    assert_eq!(n, 0, "scharr_spatial_gradient_separable_f32");

    let mut prev = LkPyramidU8::new(&src_u8, 21, 3, true)?;
    let mut next = LkPyramidU8::new(&src_u8, 21, 3, false)?;
    let n = steady_allocs(|| {
        prev.rebuild(&src_u8, 21, 3, true).unwrap();
        next.rebuild(&src_u8, 21, 3, false).unwrap();
    });
    assert_eq!(n, 0, "LkPyramidU8::rebuild");

    // ORB on a real frame (every level keeps keypoints). The allocation-free
    // blur needs AVX2 on x86-64.
    #[cfg(target_arch = "x86_64")]
    let simd_blur = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let simd_blur = cfg!(target_arch = "aarch64");
    if simd_blur {
        let png = kornia_io::png::read_image_png_mono8(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/data/mh01_frame1.png"),
        )?;
        let frame = Image::<u8, 1>::new(png.size(), png.as_slice().to_vec())?;
        let orb = OrbDetector {
            n_keypoints: 1000,
            ..OrbDetector::default()
        };
        let (mut scratch, mut feats) = (OrbScratch::default(), OrbFeatures::default());
        let n = steady_allocs(|| {
            orb.detect_and_extract_u8_into(&frame, &mut scratch, &mut feats)
                .unwrap()
        });
        assert!(feats.len() > 900, "{} ORB features", feats.len());
        assert_eq!(n, 0, "OrbDetector::detect_and_extract_u8_into");
    }

    let png = kornia_io::png::read_image_png_mono8(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/mh01_frame1.png"),
    )?;
    let frame = Image::<u8, 1>::new(png.size(), png.as_slice().to_vec())?;
    let orb = OrbCvDetector {
        n_features: 1000,
        ..OrbCvDetector::default()
    };
    let (mut scratch, mut feats) = (OrbCvScratch::default(), OrbFeatures::default());
    let n = steady_allocs(|| {
        orb.detect_and_extract_u8_into(&frame, &mut scratch, &mut feats)
            .unwrap()
    });
    assert_eq!(feats.len(), 1000);
    assert_eq!(n, 0, "OrbCvDetector::detect_and_extract_u8_into");

    // The SLAM frontend kernels: table remap, corners, window LK.
    let n_px = size.width * size.height;
    let map_x = Image::<f32, 1>::new(
        size,
        (0..n_px)
            .map(|i| (i % size.width) as f32 * 0.98 + 3.3)
            .collect(),
    )?;
    let map_y = Image::<f32, 1>::new(
        size,
        (0..n_px)
            .map(|i| (i / size.width) as f32 * 0.97 + 5.7)
            .collect(),
    )?;
    for quant in [RemapQuantisation::Q10Trunc, RemapQuantisation::OpenCvQ5] {
        let table = RemapTable::from_maps(&map_x, &map_y, size, quant)?;
        let mut rectified = Image::<u8, 1>::from_size_val(size, 0)?;
        let n = steady_allocs(|| remap_u8_table(&frame, &mut rectified, &table).unwrap());
        assert_eq!(n, 0, "remap_u8_table {quant:?}");
    }

    let params = GoodFeaturesParams {
        max_corners: 200,
        quality: 0.01,
        min_spacing_px: 23.0,
        border_px: 9,
        half_resolution: false,
    };
    let occupied = [[100.0, 100.0], [400.0, 300.0]];
    let (mut gf_scratch, mut corners) = (GoodFeaturesScratch::default(), Vec::new());
    for half_resolution in [false, true] {
        let params = GoodFeaturesParams {
            half_resolution,
            ..params
        };
        let n = steady_allocs(|| {
            corners.clear();
            good_features_to_track(&frame, &occupied, &params, &mut gf_scratch, &mut corners);
        });
        assert!(corners.len() > 50, "{} corners", corners.len());
        assert_eq!(n, 0, "good_features_to_track (half {half_resolution})");
    }
    let mut refined = corners.clone();
    let n = steady_allocs(|| {
        refined.copy_from_slice(&corners);
        corner_sub_pix(&frame, &mut refined, 5, 30, 0.01);
    });
    assert_eq!(n, 0, "corner_sub_pix");

    let png2 = kornia_io::png::read_image_png_mono8(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/mh01_frame2.png"),
    )?;
    let frame2 = Image::<u8, 1>::new(png2.size(), png2.as_slice().to_vec())?;
    let mut prev = LkFrame::new(&frame, 11, 0)?;
    let mut next = LkFrame::new(&frame2, 11, 1)?;
    let n = steady_allocs(|| {
        prev.rebuild(&frame, 0).unwrap();
        next.rebuild(&frame2, 1).unwrap();
        prev.build_coarse(2).unwrap();
        next.build_coarse(2).unwrap();
    });
    assert_eq!(n, 0, "LkFrame::rebuild + build_coarse");
    let mut template = LkTemplate::default();
    let mut tracked = 0;
    let n = steady_allocs(|| {
        tracked = 0;
        for &p in &refined {
            for level in [0, 1] {
                if extract_template(&prev, p, level, 11, &mut template) {
                    let track = track_template(&template, &next, p, 8, 0.01);
                    tracked += usize::from(track.status);
                }
            }
        }
    });
    assert!(tracked > refined.len(), "{tracked} tracks");
    assert_eq!(n, 0, "extract_template + track_template");

    // SIFT into caller-owned workspace & output (256x256 textured image).
    let (sw, sh) = (256usize, 256usize);
    let mut seed = 0x2545F491u32;
    let sift_img: Vec<f32> = (0..sw * sh)
        .map(|i| {
            let (x, y) = ((i % sw) as f32, (i / sw) as f32);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((seed >> 16) & 31) as f32 - 16.0;
            128.0 + 60.0 * (x * 0.21).sin() * (y * 0.17).cos() + 40.0 * ((x + y) * 0.05).sin() + n
        })
        .collect();
    let sift_cfg = SiftConfig::default();
    let max_kp = 4096usize;
    let mut sift_ws = SiftWorkspace::new(sw, sh, max_kp);
    let zero_kp = SiftKeypoint {
        x: 0.0,
        y: 0.0,
        size: 0.0,
        angle: 0.0,
        response: 0.0,
        octave: 0,
    };
    let mut sift_kps = vec![zero_kp; max_kp];
    let mut sift_desc = vec![0.0f32; max_kp * DESCR_LEN];

    for fo in [FirstOctave::Native, FirstOctave::Double] {
        let mut count = 0usize;
        let allocs = steady_allocs(|| {
            let mut out = SiftOutput {
                keypoints: &mut sift_kps,
                descriptors: &mut sift_desc,
            };
            count = sift_detect_and_compute_into(
                &mut sift_ws,
                &sift_img,
                sw,
                sh,
                &sift_cfg,
                fo,
                usize::MAX,
                false,
                &mut out,
            )
            .unwrap();
        });
        assert!(
            count > 20,
            "expected > 20 SIFT keypoints ({fo:?}), got {count}"
        );
        assert_eq!(allocs, 0, "sift_detect_and_compute_into ({fo:?})");
    }

    // Overflow case: output capacity smaller than detected keypoints.
    let overflow_cap = 16usize;
    let mut overflow_kps = vec![zero_kp; overflow_cap];
    let mut overflow_desc = vec![0.0f32; overflow_cap * DESCR_LEN];
    let mut overflow_count = 0usize;
    let allocs = steady_allocs(|| {
        let mut out = SiftOutput {
            keypoints: &mut overflow_kps,
            descriptors: &mut overflow_desc,
        };
        overflow_count = sift_detect_and_compute_into(
            &mut sift_ws,
            &sift_img,
            sw,
            sh,
            &sift_cfg,
            FirstOctave::Double,
            usize::MAX,
            false,
            &mut out,
        )
        .unwrap();
    });
    assert_eq!(overflow_count, overflow_cap);
    assert_eq!(allocs, 0, "sift_detect_and_compute_into overflow");

    // Empty output slice with `max_keypoints == 0` workspace makes 0 allocations.
    let mut zero_kp_ws = SiftWorkspace::new(sw, sh, 0);
    let mut empty_count = usize::MAX;
    let allocs = steady_allocs(|| {
        let mut out = SiftOutput {
            keypoints: &mut [],
            descriptors: &mut [],
        };
        empty_count = sift_detect_and_compute_into(
            &mut zero_kp_ws,
            &sift_img,
            sw,
            sh,
            &sift_cfg,
            FirstOctave::Double,
            usize::MAX,
            false,
            &mut out,
        )
        .unwrap();
    });
    assert_eq!(empty_count, 0);
    assert_eq!(allocs, 0, "sift_detect_and_compute_into empty output");
    Ok(())
}
