//! Steady-state heap-allocation regression test for gradient cluster reuse in `AprilTagDecoder`.

use kornia_apriltag::{
    decoder::Detection,
    family::TagFamilyKind,
    segmentation::{
        find_connected_components, find_gradient_clusters, find_gradient_clusters_cached,
    },
    threshold::{adaptive_threshold, TileMinMax},
    union_find::UnionFind,
    utils::Pixel,
    AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::Image;
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
// Per-cluster vectors before reuse were 4,096..=65,536 bytes each (244+ allocs/frame).
static LARGE_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_alloc(size: usize) {
    ALLOC_BYTES.fetch_add(size, Ordering::Relaxed);
    if size >= 4096 {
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

fn counters() -> (usize, usize) {
    (
        ALLOC_BYTES.load(Ordering::Relaxed),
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

#[test]
fn apriltag_decoder_reuses_gradient_cluster_buffers() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = read_image_jpeg_rgb8(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/apriltags_tag36h11.jpg"),
    )?;
    let mut scene = Image::<u8, 1>::from_size_val(rgb.size(), 0)?;
    gray_from_rgb_u8(&rgb, &mut scene)?;
    let blank = Image::<u8, 1>::from_size_val(scene.size(), 128)?;

    for num_threads in [1usize, 4usize] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?;

        let cfg = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;
        let mut decoder = AprilTagDecoder::new(cfg.clone(), scene.size())?;
        let mut fresh = AprilTagDecoder::new(cfg, scene.size())?;
        let mut expected = pool.install(|| fresh.decode(&scene))?;
        canonicalize(&mut expected);
        assert_eq!(expected.len(), 6);

        // Warm up decoder buffers and worker thread-locals.
        for _ in 0..10 {
            let dets = pool.install(|| decoder.decode(&scene))?;
            assert_eq!(dets.len(), 6);
            decoder.clear();
        }

        const ITERS: usize = 10;
        let (b_bytes, b_large) = counters();
        for _ in 0..ITERS {
            let dets = pool.install(|| decoder.decode(&scene))?;
            assert_eq!(dets.len(), 6);
            decoder.clear();
        }
        let (a_bytes, a_large) = counters();
        let bytes = a_bytes - b_bytes;
        let large = a_large - b_large;

        // Without cluster reuse this scene allocates >13 MB and >2,400 buffers >=4 KiB over 10 frames.
        assert!(
            large <= ITERS * 10,
            "large allocs (>=4 KiB) over {ITERS} frames at {num_threads}T: {large}"
        );
        assert!(
            bytes <= ITERS * 128 * 1024,
            "allocated bytes over {ITERS} frames at {num_threads}T: {bytes}"
        );

        // Reuse across tagged -> blank -> tagged and back-to-back without clear() matches fresh.
        let blank_dets = pool.install(|| decoder.decode(&blank))?;
        assert!(blank_dets.is_empty());
        decoder.clear();
        let mut after_blank = pool.install(|| decoder.decode(&scene))?;
        let mut without_clear = pool.install(|| decoder.decode(&scene))?;
        canonicalize(&mut after_blank);
        canonicalize(&mut without_clear);
        assert_eq!(after_blank, expected);
        assert_eq!(without_clear, expected);
    }

    // Exact per-point equivalence between chunked cached clusters and reference find_gradient_clusters.
    let mut bin = Image::from_size_val(scene.size(), Pixel::Skip)?;
    adaptive_threshold(&scene, &mut bin, &mut TileMinMax::new(scene.size(), 4), 5)?;
    let mut uf = UnionFind::new(bin.as_slice().len());
    find_connected_components(&bin, &mut uf)?;
    let ref_map = find_gradient_clusters(&bin, &uf);
    let cached_strips = find_gradient_clusters_cached(&bin, &mut uf);
    type ClusterPoints = std::collections::HashMap<(usize, usize), Vec<(u32, u32, i16, i16)>>;
    let mut cached_merged: ClusterPoints = ClusterPoints::new();
    for strip in cached_strips {
        for (k, v) in strip {
            cached_merged.entry(k).or_default().extend(
                v.into_iter()
                    .map(|g| (g.pos.x, g.pos.y, g.gx as i16, g.gy as i16)),
            );
        }
    }
    let ref_norm: ClusterPoints = ref_map
        .into_iter()
        .map(|(k, v)| {
            let mut pts: Vec<_> = v
                .into_iter()
                .map(|g| (g.pos.x, g.pos.y, g.gx as i16, g.gy as i16))
                .collect();
            pts.sort_unstable();
            (k, pts)
        })
        .collect();
    cached_merged.values_mut().for_each(|v| v.sort_unstable());
    assert_eq!(cached_merged, ref_norm);

    Ok(())
}
