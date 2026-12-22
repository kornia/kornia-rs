//! A reused [`AprilTagDecoder`] must keep its gradient cluster buffers from frame to frame.
//!
//! Its own test binary, because it counts the bytes that the whole process requests.

use kornia_apriltag::{
    errors::AprilTagError, family::TagFamilyKind, AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::Image;
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

static REQUESTED_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, plus a running total of the bytes requested from it.
struct ByteCounter;

// SAFETY: every method passes its arguments to `System` unchanged; the counter does not allocate.
// The default `alloc_zeroed` goes through `alloc`, so it is counted too.
unsafe impl GlobalAlloc for ByteCounter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        REQUESTED_BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: the caller keeps the contract of `alloc`, which is the same for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        REQUESTED_BYTES.fetch_add(size, Relaxed);
        // SAFETY: `block` came from `System` with this layout, and the caller checked `size`.
        unsafe { System.realloc(block, layout, size) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: `block` came from `System` with this layout.
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static COUNTER: ByteCounter = ByteCounter;

/// Runs `work` and returns its result with the bytes requested meanwhile.
fn count_bytes<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = REQUESTED_BYTES.load(Relaxed);
    let result = work();
    (result, REQUESTED_BYTES.load(Relaxed) - before)
}

#[test]
fn repeated_decodes_do_not_allocate_cluster_buffers() -> Result<(), Box<dyn std::error::Error>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/apriltags_tag36h11.jpg");
    let color = read_image_jpeg_rgb8(path)?;
    let mut photo = Image::<u8, 1>::from_size_val(color.size(), 0)?;
    gray_from_rgb_u8(&color, &mut photo)?;
    let blank = Image::<u8, 1>::from_size_val(photo.size(), 128)?;
    let config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;

    for num_threads in [1usize, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?;
        pool.install(|| -> Result<(), AprilTagError> {
            let mut decoder = AprilTagDecoder::new(config.clone(), photo.size())?;
            // The first frame has to allocate the cluster buffers, which take most of its bytes.
            let (tags, first) = count_bytes(|| decoder.decode(&photo));
            assert_eq!(tags?.len(), 6);

            // An empty frame and `clear` must not free the buffers either.
            for blank_between in [false, true] {
                // A buffer allocated per frame counts in every round. The smallest round leaves
                // out a worker thread that grows its quad fitting scratch late.
                let mut repeated = usize::MAX;
                for _ in 0..5 {
                    let (tags, bytes) = count_bytes(|| -> Result<_, AprilTagError> {
                        if blank_between {
                            decoder.decode(&blank)?;
                            decoder.clear();
                        }
                        decoder.decode(&photo)
                    });
                    assert_eq!(tags?.len(), 6);
                    repeated = repeated.min(bytes);
                }
                assert!(
                    repeated < first / 4,
                    "{repeated} bytes per repeated frame, {first} for the first one \
                     ({num_threads} threads, blank_between: {blank_between})"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}
