//! Steady-state calls of the frontend kernels make no heap allocation.
//!
//! A counting global allocator for this test binary only; everything runs in
//! one `#[test]` so no other test allocates concurrently.

use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{
    corner_sub_pix, fast_detect_cells_u8_into, good_features_to_track, CellDetectConfig,
    CellDetectScratch, CellGridOptions, GoodFeaturesParams, GoodFeaturesScratch, OrbCvDetector,
    OrbCvScratch, OrbDetector, OrbFeatures, OrbScratch, Rect,
};
use kornia_imgproc::filter::scharr_spatial_gradient_separable_f32;
use kornia_imgproc::interpolation::{remap_u8_table, RemapQuantisation, RemapTable};
use kornia_imgproc::optical_flow_pyr_lk::{
    build_lk_pyramid, extract_template, track_template, LkFrame, LkPyramidU8, LkTemplate,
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

    let mut prev_f32 = build_lk_pyramid(&src_f32, 3)?;
    let mut next_f32 = build_lk_pyramid(&src_f32, 3)?;
    prev_f32.compute_gradients()?;
    let n = steady_allocs(|| {
        prev_f32.rebuild(&src_f32, 3).unwrap();
        prev_f32.compute_gradients().unwrap();
        next_f32.rebuild(&src_f32, 3).unwrap();
    });
    assert_eq!(n, 0, "LkPyramid::rebuild + compute_gradients");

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

    // Cell FAST with a threshold cascade, an inset, a mask and suppression.
    let cell_cfg = CellDetectConfig {
        cell_size: 50,
        threshold_cascade: vec![40.0, 20.0, 10.0, 5.0],
        target_per_cell: 2,
        arc_length: 9,
        border: 3,
    };
    let grid = CellGridOptions {
        roi: Rect {
            x: 0,
            y: 0,
            w: size.width,
            h: size.height,
        },
        cell_inset: 2,
        suppress_non_maxima: true,
    };
    let occupancy: Vec<bool> = (0..16 * 10).map(|i| i % 3 == 0).collect();
    let (mut cell_scratch, mut cell_kps) = (CellDetectScratch::default(), Vec::new());
    let n = steady_allocs(|| {
        fast_detect_cells_u8_into(
            &frame,
            &cell_cfg,
            grid,
            Some(&occupancy),
            &mut cell_scratch,
            &mut cell_kps,
        )
        .unwrap()
    });
    assert!(cell_kps.len() > 100, "{} cell keypoints", cell_kps.len());
    assert_eq!(n, 0, "fast_detect_cells_u8_into");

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
    Ok(())
}
