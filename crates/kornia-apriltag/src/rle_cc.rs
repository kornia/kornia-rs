use rayon::prelude::*;

use crate::{errors::AprilTagError, utils::Pixel};
use kornia_image::Image;

/// Maximum image width supported by the run encoding (`Run::col_*` are `u16`).
pub(crate) const MAX_RLE_WIDTH: usize = u16::MAX as usize;

/// The error returned for images the run encoding cannot represent.
fn image_too_large(width: usize, height: usize) -> AprilTagError {
    AprilTagError::ImageTooLarge {
        width,
        height,
        max_width: MAX_RLE_WIDTH,
        max_pixels: u32::MAX as usize,
    }
}

/// Checks that an image of `width` columns fits the `u16` run columns.
///
/// # Errors
///
/// Returns [`AprilTagError::ImageTooLarge`] if `width` exceeds [`MAX_RLE_WIDTH`].
pub(crate) fn check_rle_width(width: usize, height: usize) -> Result<(), AprilTagError> {
    if width > MAX_RLE_WIDTH {
        return Err(image_too_large(width, height));
    }
    Ok(())
}

/// A single horizontal run of non-Skip pixels.
#[derive(Clone, Copy)]
// parent at offset 0 so uf_find's hot load is immediate (no displacement).
// size as u16 (max real component = 26600 px under decimate=2; saturating_add is safe for decimate=1).
// #[repr(C)] locks this layout at 12B instead of 16B → 5 runs/cache-line vs 4.
#[repr(C)]
struct Run {
    parent: u32,
    col_start: u16,
    col_end: u16,
    size: u16,
    color: u8,
    _pad: u8,
}

/// Run-Length Encoding Connected Components.
///
/// Instead of a per-pixel UnionFind (854 KB of parent+size arrays, L3-bound),
/// we track RUNS (contiguous same-color horizontal segments). Typical frame has
/// ~4000 runs × 8 B = 32 KB → fits entirely in L1D cache. UF path traversals
/// become 5-cycle L1 hits rather than 50-cycle L3 hits.
///
/// The runs buffer is pre-allocated with worst-case capacity and shared directly
/// across Rayon threads using global run indices — eliminating the scatter phase
/// (one fewer Rayon spawn) and keeping Phase-1 root-resolution L1-warm on the
/// same core that wrote each thread's runs.
pub(crate) struct RleCC {
    /// Flat runs buffer. Layout: [thread 0 region | thread 1 region | ...].
    /// Each region has max_per_thread slots; only [base..base+count] are valid.
    runs: Vec<Run>,
    /// row_start[y] = global index of first run in row y; row_start[height] = sentinel.
    row_start: Vec<u32>,
    /// Per-run resolved root values. Sized to total_capacity; holes stay unread.
    run_vals: Vec<u32>,
    /// Actual run count per thread (set by scan_runs, consumed by fill_rep_cache).
    thread_counts: Vec<u32>,
    /// Slots allocated per thread in the runs buffer (stride).
    max_per_thread: usize,
    height: usize,
    width: usize,
}

impl RleCC {
    pub(crate) fn new(height: usize, width: usize) -> Self {
        Self {
            runs: Vec::new(),
            row_start: vec![0u32; height + 1],
            run_vals: Vec::new(),
            thread_counts: Vec::new(),
            max_per_thread: 0,
            height,
            width,
        }
    }

    /// Resize/reset for a new frame without freeing allocations.
    pub(crate) fn reset(&mut self, height: usize, width: usize) {
        self.height = height;
        self.width = width;
        if self.row_start.len() < height + 1 {
            self.row_start.resize(height + 1, 0);
        }
    }

    /// Run the full RLE-CC pipeline and write output into `rep_cache`.
    ///
    /// After this call, `rep_cache[i]` = canonical run-index for pixel i if its
    /// component has ≥ `min_size` pixels, or `u32::MAX` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`AprilTagError::ImageTooLarge`] if the image is wider than
    /// [`MAX_RLE_WIDTH`] or its run buffer cannot be indexed with `u32`.
    pub(crate) fn process(
        &mut self,
        src: &Image<Pixel, 1>,
        rep_cache: &mut Vec<u32>,
        min_size: usize,
    ) -> Result<(), AprilTagError> {
        let height = src.height();
        let width = src.width();
        let n_threads = rayon::current_num_threads().max(1);
        let strip_h = height.div_ceil(n_threads);

        // Worst-case runs per thread: runs start at x >= 1, end at x <= width - 1 and
        // each covers at least one pixel, so a row holds at most `width - 2` runs.
        let max_per_thread = width.saturating_sub(2).saturating_mul(strip_h).max(1);
        // `Run` columns are u16, and run indices (plus the `u32::MAX` sentinel) are u32.
        check_rle_width(width, height)?;
        match max_per_thread.checked_mul(n_threads) {
            Some(total) if total < u32::MAX as usize => {}
            _ => return Err(image_too_large(width, height)),
        }

        self.reset(height, width);
        self.max_per_thread = max_per_thread;

        if width < 3 || height == 0 {
            // No interior pixels → no runs; every pixel is "skip".
            let n = height * width;
            if rep_cache.len() < n {
                rep_cache.resize(n, u32::MAX);
            }
            rep_cache[..n].fill(u32::MAX);
            return Ok(());
        }

        if !self.scan_runs(src.as_slice(), height, width, n_threads, strip_h) {
            return Err(image_too_large(width, height));
        }

        for t in 1..n_threads {
            let y = t * strip_h;
            if y >= height {
                break;
            }
            let prev_start = self.row_start[y - 1] as usize;
            let a_end = (t - 1) * self.max_per_thread + self.thread_counts[t - 1] as usize;
            let cur_start = self.row_start[y] as usize;
            // When strip_h == 1 (or a strip has a single row at y == height - 1),
            // y + 1 belongs to the next thread's region or row_start[height]. Cap at
            // thread t's actual written count so we never read uninitialized slots.
            let strip_end_y = ((t + 1) * strip_h).min(height);
            let next_start = if y + 1 >= strip_end_y {
                t * self.max_per_thread + self.thread_counts[t] as usize
            } else {
                self.row_start[y + 1] as usize
            };
            let runs_ptr = RunsPtr(self.runs.as_mut_ptr());
            merge_adjacent_rows(runs_ptr, prev_start, a_end, cur_start, next_start);
        }

        fill_rep_cache_parallel(
            &self.runs,
            &self.row_start,
            &mut self.run_vals,
            height,
            width,
            min_size,
            self.max_per_thread,
            &self.thread_counts,
            rep_cache,
        );
        Ok(())
    }

    /// Scans every row into runs and performs intra-strip union-find.
    ///
    /// Returns `false` if a thread would have exceeded its `self.max_per_thread` run
    /// slots (never expected given the caller's sizing; checked defensively so a
    /// sizing mistake can never turn into an out-of-bounds write).
    fn scan_runs(
        &mut self,
        src: &[Pixel],
        height: usize,
        width: usize,
        n_threads: usize,
        strip_h: usize,
    ) -> bool {
        debug_assert!(width >= 3 && src.len() == width * height);
        let max_per_thread = self.max_per_thread;
        let total_capacity = max_per_thread * n_threads;

        // Grow the shared runs buffer to accommodate all threads' worst-case output.
        // Threads write at global offset (t * max_per_thread) with global run indices.
        // No scatter phase needed: runs are written in-place with correct global parents.
        // Initialize slots on growth only; subsequent frames reuse `self.runs` without
        // re-zeroing (while cross-strip and fill_rep_cache bounds avoid stale tails).
        if self.runs.len() < total_capacity {
            self.runs.resize(
                total_capacity,
                Run {
                    parent: 0,
                    col_start: 0,
                    col_end: 0,
                    size: 0,
                    color: 0,
                    _pad: 0,
                },
            );
        }

        let runs_ptr = RunsPtr(self.runs.as_mut_ptr());
        let src_ptr = PixelPtr(src.as_ptr());

        // Each thread returns (local_row_start: Vec<u32>, actual_count: u32), or `None`
        // if it ran out of slots. local_row_start[iy] is already a GLOBAL index
        // (base + local_offset).
        let per_thread: Option<Vec<(Vec<u32>, u32)>> = (0..n_threads)
            .into_par_iter()
            .map(move |t| {
                let y_start = t * strip_h;
                let y_end = (y_start + strip_h).min(height);
                let strip_rows = y_end.saturating_sub(y_start);
                let base = (t * max_per_thread) as u32;
                // Exclusive end of this thread's slot region in `runs`.
                let thread_end = (t + 1) * max_per_thread;

                let mut local_row_start = vec![base; strip_rows + 1];
                let mut run_idx = base;

                // Phase A: scan rows + write runs directly into the shared buffer.
                for iy in 0..strip_rows {
                    local_row_start[iy] = run_idx;
                    let y = y_start + iy;
                    let row_off = y * width;
                    let mut x = 1usize;
                    while x < width - 1 {
                        let pixel = unsafe { src_ptr.get(row_off + x) };
                        if pixel == Pixel::Skip {
                            x += 1;
                            continue;
                        }
                        let col_start = x as u16;
                        x += 1;
                        // NEON: extend run 16 bytes at a time on aarch64.
                        #[cfg(target_arch = "aarch64")]
                        // SAFETY: NEON is available on aarch64. The row is in the source,
                        // and each 16-byte load fits in the row of repr(u8) Pixels.
                        unsafe {
                            use std::arch::aarch64::*;
                            let pv = vdupq_n_u8(pixel as u8);
                            let base_ptr = src_ptr.0.add(row_off);
                            while x + 16 < width {
                                let chunk = vld1q_u8(base_ptr.add(x).cast::<u8>());
                                if vminvq_u8(vceqq_u8(chunk, pv)) == 0xFF {
                                    x += 16;
                                } else {
                                    break;
                                }
                            }
                        }
                        // AVX2: extend run 32 bytes at a time on x86_64.
                        #[cfg(target_arch = "x86_64")]
                        if crate::ops::has_avx2() {
                            // SAFETY: AVX2 confirmed by runtime probe; reads bounded by width-1.
                            unsafe {
                                use std::arch::x86_64::*;
                                let pv = _mm256_set1_epi8(pixel as u8 as i8);
                                let base_ptr = src_ptr.0.add(row_off);
                                while x + 32 < width {
                                    let chunk =
                                        _mm256_loadu_si256(base_ptr.add(x) as *const __m256i);
                                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, pv)) == -1 {
                                        x += 32;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        while x < width - 1 && unsafe { src_ptr.get(row_off + x) } == pixel {
                            x += 1;
                        }
                        let col_end = x as u16;
                        // Bounds check (once per run, not per pixel): never write past
                        // this thread's region of the shared buffer.
                        if run_idx as usize >= thread_end {
                            return None;
                        }
                        // Write directly to global slot; parent is the global run index
                        // (self-pointing root). No rebase required later.
                        // SAFETY: `run_idx < thread_end <= total_capacity == runs.len()`
                        // (checked just above), and slots [base, thread_end) are owned
                        // exclusively by this thread.
                        unsafe {
                            *runs_ptr.add(run_idx as usize) = Run {
                                parent: run_idx,
                                col_start,
                                col_end,
                                size: col_end - col_start,
                                color: pixel as u8,
                                _pad: 0,
                            };
                        }
                        run_idx += 1;
                    }
                }
                local_row_start[strip_rows] = run_idx;

                // Phase B: intra-strip UF, using global indices into the shared buffer.
                for iy in 1..strip_rows {
                    let a_start = local_row_start[iy - 1] as usize;
                    let a_end = local_row_start[iy] as usize;
                    let b_start = local_row_start[iy] as usize;
                    let b_end = local_row_start[iy + 1] as usize;
                    merge_adjacent_rows(runs_ptr, a_start, a_end, b_start, b_end);
                }

                let count = run_idx - base;
                Some((local_row_start, count))
            })
            .collect();

        self.thread_counts.clear();
        let Some(per_thread) = per_thread else {
            return false;
        };

        // Sequential: update row_start from the per-thread global row indices.
        for (t, (local_row_start, count)) in per_thread.into_iter().enumerate() {
            let y_start = t * strip_h;
            let strip_rows = (y_start + strip_h).min(height).saturating_sub(y_start);
            // Guard empty strips: threads whose y_start ≥ height have strip_rows == 0,
            // and `row_start[y_start..y_start]` would be an out-of-range slice.
            if strip_rows > 0 {
                self.row_start[y_start..y_start + strip_rows]
                    .copy_from_slice(&local_row_start[..strip_rows]);
            }
            // Only the last non-empty strip sets the sentinel for row_start[height];
            // trailing threads with strip_rows == 0 would overwrite it with their base.
            if strip_rows > 0 && y_start + strip_rows == height {
                self.row_start[height] = local_row_start[strip_rows];
            }
            self.thread_counts.push(count);
        }
        true
    }
}

// Method-based pointer wrappers: closures must use the METHOD (not .0 field access)
// so Rust 2021 precise-capture sees the whole struct (which has Send+Sync), not the
// inner raw pointer (which does not).

/// Mutable runs array pointer, shareable across Rayon threads.
/// Each thread accesses only its disjoint row range.
#[derive(Copy, Clone)]
struct RunsPtr(*mut Run);
unsafe impl Send for RunsPtr {}
unsafe impl Sync for RunsPtr {}
impl RunsPtr {
    #[inline(always)]
    fn add(self, n: usize) -> *mut Run {
        unsafe { self.0.add(n) }
    }
}

/// Read-only runs array pointer, shareable across Rayon threads.
#[derive(Copy, Clone)]
struct RunsConstPtr(*const Run);
unsafe impl Send for RunsConstPtr {}
unsafe impl Sync for RunsConstPtr {}
impl RunsConstPtr {
    #[inline(always)]
    fn add(self, n: usize) -> *const Run {
        unsafe { self.0.add(n) }
    }
    #[inline(always)]
    fn as_ptr(self) -> *const Run {
        self.0
    }
}

/// Read-only u32 slice pointer, shareable across Rayon threads.
#[derive(Copy, Clone)]
struct U32Ptr(*const u32);
unsafe impl Send for U32Ptr {}
unsafe impl Sync for U32Ptr {}
impl U32Ptr {
    #[inline(always)]
    fn add(self, n: usize) -> *const u32 {
        unsafe { self.0.add(n) }
    }
}

/// Read-only Pixel (u8) slice pointer, shareable across Rayon threads.
#[derive(Copy, Clone)]
struct PixelPtr(*const Pixel);
unsafe impl Send for PixelPtr {}
unsafe impl Sync for PixelPtr {}
impl PixelPtr {
    /// # Safety
    /// The pointer must still refer to a live, readable Pixel slice and n must
    /// be within that slice.
    #[inline(always)]
    unsafe fn get(self, n: usize) -> Pixel {
        // SAFETY: The caller guarantees that n identifies a readable Pixel.
        unsafe { *self.0.add(n) }
    }
}

/// Mutable u32 slice pointer (cache output), shareable across Rayon threads.
/// Each thread writes to a disjoint strip.
#[derive(Copy, Clone)]
struct U32MutPtr(*mut u32);
unsafe impl Send for U32MutPtr {}
unsafe impl Sync for U32MutPtr {}
impl U32MutPtr {
    #[inline(always)]
    fn add(self, n: usize) -> *mut u32 {
        unsafe { self.0.add(n) }
    }
}

/// Merge two adjacent rows' run lists: connect overlapping same-color run pairs.
/// `a_start..a_end` = runs for the upper row; `b_start..b_end` = lower row.
#[inline]
fn merge_adjacent_rows(
    runs_ptr: RunsPtr,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
) {
    if a_start == a_end || b_start == b_end {
        return;
    }
    let ptr = runs_ptr.0;
    let mut a = a_start;
    let mut b = b_start;
    while a < a_end && b < b_end {
        let ra = unsafe { &*ptr.add(a) };
        let rb = unsafe { &*ptr.add(b) };
        if ra.color == rb.color && ra.col_start < rb.col_end && rb.col_start < ra.col_end {
            uf_union(runs_ptr, a, b);
        }
        if ra.col_end <= rb.col_end {
            a += 1;
        } else {
            b += 1;
        }
    }
}

/// Path-halving find with lazy initialisation.
fn uf_find(runs_ptr: RunsPtr, mut id: usize) -> usize {
    let ptr = runs_ptr.0;
    loop {
        let p = unsafe { (*ptr.add(id)).parent as usize };
        if p == id {
            return id;
        }
        let pp = unsafe { (*ptr.add(p)).parent as usize };
        unsafe {
            (*ptr.add(id)).parent = pp as u32;
        }
        id = pp;
    }
}

/// Union by size.
fn uf_union(runs_ptr: RunsPtr, a: usize, b: usize) {
    let ra = uf_find(runs_ptr, a);
    let rb = uf_find(runs_ptr, b);
    if ra == rb {
        return;
    }
    let ptr = runs_ptr.0;
    let sa = unsafe { (*ptr.add(ra)).size };
    let sb = unsafe { (*ptr.add(rb)).size };
    if sa >= sb {
        unsafe {
            (*ptr.add(rb)).parent = ra as u32;
        }
        unsafe {
            (*ptr.add(ra)).size = sa.saturating_add(sb);
        }
    } else {
        unsafe {
            (*ptr.add(ra)).parent = rb as u32;
        }
        unsafe {
            (*ptr.add(rb)).size = sb.saturating_add(sa);
        }
    }
}

/// Two-phase parallel fill:
///
/// Phase 1 (parallel) — uf_find_const once per RUN per thread chunk.
///   Each Rayon worker resolves the same runs it wrote during scan_runs
///   → data is L1-warm on the same core, no L2/L3 miss for the UF traversal.
///
/// Phase 2 (parallel) — fill rep_cache for each thread's row strip.
///   Each worker fills only the rows whose runs it resolved in Phase 1.
fn fill_rep_cache_parallel(
    runs: &[Run],
    row_start: &[u32],
    run_vals: &mut Vec<u32>,
    height: usize,
    width: usize,
    min_size: usize,
    max_per_thread: usize,
    thread_counts: &[u32],
    rep_cache: &mut Vec<u32>,
) {
    if rep_cache.len() < height * width {
        rep_cache.resize(height * width, u32::MAX);
    }

    let n_threads = thread_counts.len().max(1);
    let total_actual: u32 = thread_counts.iter().sum();
    if total_actual == 0 {
        rep_cache[..height * width].fill(u32::MAX);
        return;
    }

    // run_vals is indexed by GLOBAL run index; holes are never read.
    // Reuse the Vec<u32> stored on RleCC to avoid per-frame heap allocation.
    let total_capacity = max_per_thread * n_threads;
    if run_vals.len() < total_capacity {
        run_vals.resize(total_capacity, 0u32);
    }

    // Fused Phase 1+2: each Rayon task resolves roots then fills rep_cache for its strip.
    // Phase 2 reads run_vals[r] only for r in [base_t, base_t+count_t) — same range Phase 1
    // just wrote → no cross-thread run_vals dependency; one fewer par_iter spawn (~50µs).
    let strip_h = height.div_ceil(n_threads);
    let runs_ptr = RunsConstPtr(runs.as_ptr());
    let run_vals_ptr = U32MutPtr(run_vals.as_mut_ptr());
    let row_start_ptr = U32Ptr(row_start.as_ptr());
    let cache_ptr = U32MutPtr(rep_cache.as_mut_ptr());
    let thread_counts_ptr = U32Ptr(thread_counts.as_ptr());
    (0..n_threads).into_par_iter().for_each(move |t| {
        let base = t * max_per_thread;
        let count = unsafe { *thread_counts_ptr.add(t) } as usize;
        // Phase 1: resolve root for each run this thread owns.
        for r in base..base + count {
            let root = uf_find_const(runs_ptr.as_ptr(), r);
            let root_size = unsafe { (*runs_ptr.add(root)).size } as usize;
            let val = if root_size >= min_size {
                root as u32
            } else {
                u32::MAX
            };
            unsafe {
                *run_vals_ptr.add(r) = val;
            }
        }
        // Phase 2: fill rep_cache for this thread's rows.
        // Strategy: pre-fill entire row with u32::MAX (one streaming store per row),
        // then overwrite only valid-component run pixels. Eliminates per-gap fills and
        // fill_x tracking; trades 2× total writes for 17× fewer fill() call sites.
        let y_start = t * strip_h;
        let y_end = (y_start + strip_h).min(height);
        let thread_end = base + count;
        for y in y_start..y_end {
            // Pre-fill whole row with sentinel (borders, gaps, and below-size runs).
            let row_off = y * width;
            let row_slice =
                unsafe { std::slice::from_raw_parts_mut(cache_ptr.add(row_off), width) };
            row_slice.fill(u32::MAX);
            // Overwrite only valid (above-min_size) run pixels with the component id.
            let r_start = unsafe { *row_start_ptr.add(y) } as usize;
            let r_end = if y + 1 == y_end {
                thread_end
            } else {
                (unsafe { *row_start_ptr.add(y + 1) }) as usize
            };
            for r in r_start..r_end {
                let val = unsafe { *run_vals_ptr.add(r) };
                if val == u32::MAX {
                    continue;
                }
                let run = unsafe { &*runs_ptr.add(r) };
                let col_s = run.col_start as usize;
                let col_e = run.col_end as usize;
                unsafe {
                    std::slice::from_raw_parts_mut(cache_ptr.add(row_off + col_s), col_e - col_s)
                }
                .fill(val);
            }
        }
    });
}

/// Read-only path traversal (no path compression).
#[inline]
fn uf_find_const(runs_ptr: *const Run, mut id: usize) -> usize {
    loop {
        let p = unsafe { (*runs_ptr.add(id)).parent as usize };
        if p == id {
            return id;
        }
        id = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;

    fn stripes(width: usize, height: usize) -> Result<Image<Pixel, 1>, Box<dyn std::error::Error>> {
        // 1-px vertical stripes: every interior pixel starts a new run.
        let data = (0..width * height)
            .map(|i| {
                if (i % width) & 1 == 0 {
                    Pixel::Black
                } else {
                    Pixel::White
                }
            })
            .collect();
        Ok(Image::new(ImageSize { width, height }, data)?)
    }

    #[test]
    fn test_one_pixel_stripes_fit_run_buffer() -> Result<(), Box<dyn std::error::Error>> {
        // Regression: the run buffer used to be sized for one run every 2 pixels,
        // so 1-px stripes wrote past the end of each thread's region.
        let (width, height) = (64, 48);
        let src = stripes(width, height)?;
        let mut rle = RleCC::new(height, width);
        let mut rep_cache = Vec::new();
        rle.process(&src, &mut rep_cache, 1)?;

        for (t, &count) in rle.thread_counts.iter().enumerate() {
            assert!(
                count as usize <= rle.max_per_thread,
                "thread {t} wrote {count} runs into {} slots",
                rle.max_per_thread
            );
        }
        let total: u32 = rle.thread_counts.iter().sum();
        assert_eq!(total as usize, (width - 2) * height);

        // Each interior column is one vertical component; borders are skipped.
        for y in 0..height {
            assert_eq!(rep_cache[y * width], u32::MAX);
            assert_eq!(rep_cache[y * width + width - 1], u32::MAX);
            for x in 1..width - 1 {
                assert_eq!(rep_cache[y * width + x], rep_cache[x]);
                assert_ne!(rep_cache[x], u32::MAX);
            }
        }
        for x in 2..width - 1 {
            assert_ne!(rep_cache[x], rep_cache[x - 1]);
        }
        Ok(())
    }

    #[test]
    fn test_rejects_width_above_u16() -> Result<(), Box<dyn std::error::Error>> {
        let (width, height) = (MAX_RLE_WIDTH + 1, 2);
        let src = Image::from_size_val(ImageSize { width, height }, Pixel::White)?;
        let mut rle = RleCC::new(height, width);
        let mut rep_cache = Vec::new();
        let res = rle.process(&src, &mut rep_cache, 1);
        assert!(matches!(res, Err(AprilTagError::ImageTooLarge { .. })));
        Ok(())
    }

    #[test]
    fn test_tiny_images() -> Result<(), Box<dyn std::error::Error>> {
        for (width, height) in [(1, 5), (2, 5), (5, 1), (3, 3)] {
            let src = Image::from_size_val(ImageSize { width, height }, Pixel::White)?;
            let mut rle = RleCC::new(height, width);
            let mut rep_cache = Vec::new();
            rle.process(&src, &mut rep_cache, 100)?;
            assert!(rep_cache[..width * height].iter().all(|&v| v == u32::MAX));
        }
        Ok(())
    }

    fn poison_runs_for_pool(
        rle: &mut RleCC,
        width: usize,
        height: usize,
        n_threads: usize,
        color: Pixel,
    ) {
        let strip_h = height.div_ceil(n_threads);
        let max_per_thread = width.saturating_sub(2).saturating_mul(strip_h).max(1);
        let total_capacity = max_per_thread * n_threads;
        // Fill with wrong-but-in-range full-width Run entries. If merge_adjacent_rows
        // reads into the unwritten tail of a thread's region, the full-width poisoned
        // run bridges separated blocks on the row above into a single component.
        rle.runs.clear();
        rle.runs.extend((0..total_capacity).map(|i| Run {
            parent: i as u32,
            col_start: 1,
            col_end: width.saturating_sub(1) as u16,
            size: 1,
            color: color as u8,
            _pad: 0,
        }));
    }

    fn assert_matches_single_thread(
        src: &Image<Pixel, 1>,
        n_threads: usize,
        min_size: usize,
        poison_color: Pixel,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (width, height) = (src.width(), src.height());
        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let pool_n = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()?;

        let expected = pool_1.install(|| -> Result<Vec<u32>, AprilTagError> {
            let mut rle = RleCC::new(height, width);
            let mut rep_cache = Vec::new();
            rle.process(src, &mut rep_cache, min_size)?;
            Ok(rep_cache)
        })?;

        let actual = pool_n.install(|| -> Result<Vec<u32>, AprilTagError> {
            let mut rle = RleCC::new(height, width);
            poison_runs_for_pool(&mut rle, width, height, n_threads, poison_color);
            let mut rep_cache = Vec::new();
            rle.process(src, &mut rep_cache, min_size)?;
            Ok(rep_cache)
        })?;

        assert_eq!(actual.len(), expected.len());
        let mut map_exp_to_act = rustc_hash::FxHashMap::default();
        let mut map_act_to_exp = rustc_hash::FxHashMap::default();
        for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert_eq!(
                e == u32::MAX,
                a == u32::MAX,
                "pixel {i} foreground mismatch: expected {e}, got {a}"
            );
            if e != u32::MAX {
                if let Some(&prev_a) = map_exp_to_act.get(&e) {
                    assert_eq!(prev_a, a, "pixel {i} split component {e}");
                } else {
                    map_exp_to_act.insert(e, a);
                }
                if let Some(&prev_e) = map_act_to_exp.get(&a) {
                    assert_eq!(prev_e, e, "pixel {i} merged distinct components");
                } else {
                    map_act_to_exp.insert(a, e);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_strip_height_one_with_poisoned_runs_matches_single_thread(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // height == 8 with 8 threads => strip_h == 1.
        // Rows 0..4 hold two separated white blocks ([2..10] and [20..28]); rows 4..8 are Skip.
        // A full-width poisoned entry in thread 4's unwritten tail merges both blocks on main.
        let (width, height) = (32, 8);
        let mut data = vec![Pixel::Skip; width * height];
        for y in 0..4 {
            for x in 2..10 {
                data[y * width + x] = Pixel::White;
            }
            for x in 20..28 {
                data[y * width + x] = Pixel::White;
            }
        }
        let src = Image::new(ImageSize { width, height }, data)?;
        assert_matches_single_thread(&src, 8, 1, Pixel::White)?;
        Ok(())
    }

    #[test]
    fn test_last_row_strip_boundary_with_empty_trailing_strips(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // height == 9 with 8 threads => strip_h == 2; thread 4 covers only row 8
        // (y == height - 1), and threads 5..8 have strip_rows == 0.
        // Rows 0..8 hold two separated white blocks; row 8 is Skip so merge_adjacent_rows
        // at t=4 bridges both blocks on main via the overwritten row_start[9].
        let (width, height) = (32, 9);
        let mut data = vec![Pixel::Skip; width * height];
        for y in 0..8 {
            for x in 2..10 {
                data[y * width + x] = Pixel::White;
            }
            for x in 20..28 {
                data[y * width + x] = Pixel::White;
            }
        }
        let src = Image::new(ImageSize { width, height }, data)?;
        assert_matches_single_thread(&src, 8, 1, Pixel::White)?;

        // Also assert row_start[height] directly matches the last non-empty thread's
        // end offset (thread 4 covers row 8; threads 5..8 are empty).
        let pool_8 = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
        let (sentinel, expected_end) =
            pool_8.install(|| -> Result<(usize, usize), AprilTagError> {
                let mut rle = RleCC::new(height, width);
                let mut rep_cache = Vec::new();
                rle.process(&src, &mut rep_cache, 1)?;
                let last_active = 4usize;
                let expected =
                    last_active * rle.max_per_thread + rle.thread_counts[last_active] as usize;
                Ok((rle.row_start[height] as usize, expected))
            })?;
        assert_eq!(sentinel, expected_end);
        Ok(())
    }
}
