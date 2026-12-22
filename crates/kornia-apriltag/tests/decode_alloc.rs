//! Heap-allocation and buffer-reuse regression tests for `decode_tags` and `AprilTagDecoder`.

use kornia_algebra::Vec2F32;
use kornia_apriltag::{
    decoder::{decode_tags, Detection},
    errors::AprilTagError,
    family::{TagFamily, TagFamilyKind},
    quad::{fit_quads, Quad},
    segmentation::{find_connected_components, find_gradient_clusters},
    threshold::{adaptive_threshold, TileMinMax},
    union_find::UnionFind,
    utils::Pixel,
    AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
// Sharpening buffers are 256..=484 bytes; thread-pool split nodes are 40 bytes.
static LARGE_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_alloc(size: usize) {
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    if size >= 128 {
        LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: forwards every call unchanged to `System`; updating static atomics never allocates.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: upholds caller's `GlobalAlloc::alloc` contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: upholds caller's `GlobalAlloc::alloc_zeroed` contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        // SAFETY: upholds caller's `GlobalAlloc::realloc` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_counts() -> (usize, usize) {
    (
        ALLOCS.load(Ordering::Relaxed),
        LARGE_ALLOCS.load(Ordering::Relaxed),
    )
}

fn canonicalize(dets: &mut [Detection]) {
    dets.sort_by(|a, b| {
        a._family_idx
            .cmp(&b._family_idx)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.center.x.total_cmp(&b.center.x))
            .then_with(|| a.center.y.total_cmp(&b.center.y))
            .then_with(|| a.decision_margin.total_cmp(&b.decision_margin))
    });
}

fn paint_tag(
    canvas: &mut [u8],
    canvas_w: usize,
    origin: (usize, usize),
    cell_px: usize,
    family: &TagFamily,
    code: usize,
) -> Quad {
    let pad = 2usize;
    let patch = family.total_width + 2 * pad;
    let (outer, border) = if family.reversed_border {
        (0, 255)
    } else {
        (255, 0)
    };
    let min_c = (family.width_at_border as isize - family.total_width as isize) / 2;
    let fill = |buf: &mut [u8], cx: usize, cy: usize, val: u8| {
        let (px0, py0) = ((origin.0 + cx) * cell_px, (origin.1 + cy) * cell_px);
        for dy in 0..cell_px {
            let row = (py0 + dy) * canvas_w;
            buf[row + px0..row + px0 + cell_px].fill(val);
        }
    };

    for cy in 0..patch {
        for cx in 0..patch {
            fill(canvas, cx, cy, outer);
        }
    }
    let wb = family.width_at_border as isize;
    for gy in 0..family.total_width {
        for gx in 0..family.total_width {
            let (tx, ty) = (gx as isize + min_c, gy as isize + min_c);
            if (0..wb).contains(&tx)
                && (0..wb).contains(&ty)
                && (tx == 0 || tx == wb - 1 || ty == 0 || ty == wb - 1)
            {
                fill(canvas, pad + gx, pad + gy, border);
            }
        }
    }
    for i in 0..family.nbits {
        let gx = (family.bit_x[i] as isize - min_c) as usize;
        let gy = (family.bit_y[i] as isize - min_c) as usize;
        let val = if ((code >> (family.nbits - 1 - i)) & 1) == 1 {
            255
        } else {
            0
        };
        fill(canvas, pad + gx, pad + gy, val);
    }

    let off = (pad as isize - min_c) as usize;
    let (x0, y0) = (
        ((origin.0 + off) * cell_px) as f32,
        ((origin.1 + off) * cell_px) as f32,
    );
    let span = (family.width_at_border * cell_px) as f32;
    Quad {
        corners: [
            Vec2F32::new(x0, y0),
            Vec2F32::new(x0 + span, y0),
            Vec2F32::new(x0 + span, y0 + span),
            Vec2F32::new(x0, y0 + span),
        ],
        reversed_border: family.reversed_border,
        ..Default::default()
    }
}

#[test]
fn decode_tags_reuses_sharpening_buffer_across_threads() -> Result<(), Box<dyn std::error::Error>> {
    let families = [
        (
            TagFamilyKind::TagCircle49H12,
            TagFamily::tagcircle49_h12()?.with_max_hamming(1)?,
        ),
        (
            TagFamilyKind::Tag36H11,
            TagFamily::tag36_h11()?.with_max_hamming(1)?,
        ),
        (
            TagFamilyKind::Tag25H9,
            TagFamily::tag25_h9()?.with_max_hamming(1)?,
        ),
        (
            TagFamilyKind::Tag16H5,
            TagFamily::tag16_h5()?.with_max_hamming(1)?,
        ),
    ];
    let strict: Vec<_> = families
        .iter()
        .map(|(k, f)| Ok((k.clone(), f.clone().with_max_hamming(0)?)))
        .collect::<Result<_, AprilTagError>>()?;

    // 1-bit-perturbed tags across all 4 widths (11, 10, 9, 8) plus one unmatchable Tag36H11 quad.
    let (cw, ch) = (96 * 6, 20 * 6);
    let mut pixels = vec![255u8; cw * ch];
    let perturbed: Vec<Quad> = families
        .iter()
        .zip([1usize, 20, 38, 55])
        .map(|((_, fam), ox)| paint_tag(&mut pixels, cw, (ox, 2), 6, fam, fam.code_data[0] ^ 1))
        .collect();
    let q_fail = paint_tag(
        &mut pixels,
        cw,
        (74, 2),
        6,
        &families[1].1,
        families[1].1.code_data[0] ^ 0b1_1111,
    );
    let canvas = Image::<u8, 1>::new(
        ImageSize {
            width: cw,
            height: ch,
        },
        pixels,
    )?;
    let base_quads: Vec<Quad> = (0..4).flat_map(|_| perturbed.iter().cloned()).collect();
    let mut mixed_quads = vec![q_fail];
    mixed_quads.extend(perturbed.iter().cloned());

    // Real scene fixture for scene-level allocation guard and tagged -> blank -> tagged reuse.
    let rgb = read_image_jpeg_rgb8(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/apriltags_tag36h11.jpg"),
    )?;
    let mut scene = Image::<u8, 1>::from_size_val(rgb.size(), 0)?;
    gray_from_rgb_u8(&rgb, &mut scene)?;
    let blank = Image::<u8, 1>::from_size_val(scene.size(), 128)?;

    let mut scene_cfg = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;
    scene_cfg.downscale_factor = 1;
    let mut bin = Image::from_size_val(scene.size(), Pixel::Skip)?;
    let mut tmm = TileMinMax::new(bin.size(), 4);
    let mut uf = UnionFind::new(bin.as_slice().len());
    adaptive_threshold(&scene, &mut bin, &mut tmm, 5)?;
    find_connected_components(&bin, &mut uf)?;
    let scene_quads = fit_quads(&bin, &[find_gradient_clusters(&bin, &uf)], &scene_cfg);
    assert!(scene_quads.len() > 20);

    let mut prev_mixed = None;
    for num_threads in [1usize, 4usize] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?;

        // Warm every worker thread at max family size (11x11) and warm split queues.
        pool.broadcast(|_| {
            let mut warm = [perturbed[0].clone(), perturbed[0].clone()];
            assert!(decode_tags(&canvas, &mut warm, &strict, false, 0.25, 2.0).is_empty());
        });
        assert!(pool
            .install(|| decode_tags(&canvas, &mut base_quads.clone(), &strict, false, 0.25, 2.0))
            .is_empty());

        for _ in 0..10 {
            let mut quads = base_quads.clone();
            let (b_all, b_large) = alloc_counts();
            let out = pool.install(|| decode_tags(&canvas, &mut quads, &strict, false, 0.25, 2.0));
            let (a_all, a_large) = alloc_counts();
            assert!(out.is_empty());
            assert_eq!(a_large - b_large, 0, "large allocs at {num_threads}T");
            assert!(
                a_all - b_all <= base_quads.len(),
                "total allocs at {num_threads}T"
            );
        }

        // Mixed-width multi-family decode (including a failed quad) stays exact across 1T and 4T.
        let mut mixed = pool.install(|| {
            decode_tags(
                &canvas,
                &mut mixed_quads.clone(),
                &families,
                false,
                0.25,
                2.0,
            )
        });
        canonicalize(&mut mixed);
        assert_eq!(mixed.len(), 4);
        for (det, (kind, _)) in mixed.iter().zip(&families) {
            assert_eq!((&det.tag_family_kind, det.id, det.hamming), (kind, 0, 1));
            assert!(det.decision_margin > 0.0);
        }
        if let Some(prev) = &prev_mixed {
            assert_eq!(&mixed, prev);
        }
        prev_mixed = Some(mixed);

        // Real-scene allocation bound and reused decoder across tagged -> blank -> tagged.
        let mut sq = scene_quads.clone();
        let (_, b_scene) = alloc_counts();
        let scene_dets =
            pool.install(|| decode_tags(&scene, &mut sq, &families[1..2], true, 0.25, 2.0));
        let used_scene = alloc_counts().1 - b_scene;
        assert!(scene_dets.len() >= 5);
        assert!(
            used_scene <= scene_dets.len() * 3 + 4,
            "used_scene={used_scene}"
        );

        let (mut first, blank_reused, mut second, mut fresh_tagged, fresh_blank) =
            pool.install(|| -> Result<_, AprilTagError> {
                let cfg = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;
                let mut reused = AprilTagDecoder::new(cfg.clone(), scene.size())?;
                let first = reused.decode(&scene)?;
                reused.clear();
                let blank_reused = reused.decode(&blank)?;
                reused.clear();
                let second = reused.decode(&scene)?;
                let mut fa = AprilTagDecoder::new(cfg.clone(), scene.size())?;
                let mut fb = AprilTagDecoder::new(cfg, scene.size())?;
                Ok((
                    first,
                    blank_reused,
                    second,
                    fa.decode(&scene)?,
                    fb.decode(&blank)?,
                ))
            })?;
        assert_eq!(first.len(), 6);
        assert!(blank_reused.is_empty() && blank_reused == fresh_blank);
        for d in [&mut first, &mut second, &mut fresh_tagged] {
            canonicalize(d);
        }
        assert_eq!(first, fresh_tagged);
        assert_eq!(second, fresh_tagged);
    }

    Ok(())
}
