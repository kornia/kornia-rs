//! Contour finding implementation based on Suzuki and Abe (1985).
//!
//! This module provides efficient contour detection in binary images using the
//! Suzuki-Abe border-tracing algorithm. It supports multiple retrieval modes to
//! control hierarchy handling and approximation methods to compress contour points.
//!
//! # Performance
//!
//! For large images (>= 1920x1080), binarization is parallelized via Rayon.
//! The [`FindContoursExecutor`] reuses internal buffers across multiple calls,
//! making it suitable for processing video streams with minimal allocation overhead.

use crate::parallel::prelude::*;
use kornia_image::Image;
use std::ops::Range;

// `trace_border` uses its 8-direction encoding inline; no module-level tables needed.

/// Minimum image area in pixels above which binarisation is parallelised via Rayon
const PARALLEL_THRESHOLD: usize = 1920 * 1080;

/// Controls which contours are returned by find_contours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalMode {
    /// Return only the outermost contours.
    External,
    /// Return all contours without hierarchy.
    List,
    /// Return all contours with a two-level hierarchy (outer + holes).
    CComp,
    /// Return all contours with full hierarchy.
    Tree,
}

/// Controls how contour points are stored after tracing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourApproximationMode {
    /// Store every border pixel, no compression.
    None,
    /// Store only the endpoints of horizontal, vertical, and diagonal segments.
    Simple,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BorderType {
    Outer,
    Hole,
}

/// A single contour: an ordered list of `[x, y]` pixel coordinates.
pub type Contour = Vec<[i32; 2]>;

/// Hierarchy entry: `[next, prev, first_child, parent]` indices into the contours array.
///
/// Each value is a 0-based index into the contours vector, or -1 if no link exists.
pub type HierarchyEntry = [i32; 4];

/// Error type returned by contour-finding functions.
#[derive(Debug, thiserror::Error)]
pub enum ContoursError {
    /// Returned when the number of distinct borders exceeds [`i16::MAX`].
    #[error("find_contours: too many borders (nbd overflow)")]
    NbdOverflow,
}

/// Output of [`find_contours`] and [`FindContoursExecutor::find_contours`].
#[derive(Debug)]
pub struct ContoursResult {
    /// Detected contours, one per border found in the image.
    pub contours: Vec<Contour>,
    /// Hierarchy entries parallel to contours.
    ///
    /// Empty if retrieval mode is [`RetrievalMode::External`] or [`RetrievalMode::List`].
    pub hierarchy: Vec<HierarchyEntry>,
}

/// Zero-copy view into the executor's internal buffers — borrows the arena
/// instead of copying each contour into its own `Vec<[i32; 2]>`. Use this
/// when the caller can process contours via slices and doesn't need owned
/// `Vec<Contour>`. Drops the per-contour allocation tax that dominates the
/// sparse-image path (many tiny contours = many tiny mallocs).
pub struct ContoursView<'a> {
    /// Flat point storage for all contours; index ranges via `ranges`.
    pub arena: &'a [[i32; 2]],
    /// One range per contour, slicing into `arena`.
    pub ranges: &'a [core::ops::Range<usize>],
    /// Hierarchy entries parallel to `ranges` (filled only for `Ccomp`/`Tree`
    /// retrieval modes; empty for `External`/`List`).
    pub hierarchy: &'a [HierarchyEntry],
}

impl<'a> ContoursView<'a> {
    /// Number of contours in the view.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }
    /// Returns true if there are no contours.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
    /// Borrow the i-th contour as a slice. Panics if `i >= self.len()`.
    pub fn contour(&self, i: usize) -> &'a [[i32; 2]] {
        &self.arena[self.ranges[i].clone()]
    }
    /// Iterate contours as slices.
    pub fn iter_contours(&self) -> impl Iterator<Item = &'a [[i32; 2]]> + '_ {
        let arena = self.arena;
        self.ranges.iter().map(move |r| &arena[r.clone()])
    }
}

/// Neighbour offsets pre-computed from the padded-image stride.
///
/// The trace function only needs the "N" entry to recover the padded-buffer
/// stride; the full 16-entry deltas are computed inline. We keep the 8-entry
/// table here so `TracerOffsets` retains a stable role across future tweaks.
struct TracerOffsets {
    /// Flat-offset per direction (dir 2 = N = -padded_w).
    o8: [isize; 8],
}

/// Per-border start position and metadata, passed together to trace_border.
/// The outer/hole specialisation is done at the call site via const-generic
/// `trace_border::<true|false>`, so no `is_outer` field here.
struct TracerStart {
    idx: usize,
    row: i32,
    col: i32,
    nbd: i16,
    method: ContourApproximationMode,
}

/// Heap buffers used by [`FindContoursExecutor`] for contour finding.
struct WorkBuffers {
    /// Padded image buffer for the border-tracing algorithm.
    img: Vec<i16>,
    /// Contour point storage, indexed by ranges.
    arena: Vec<[i32; 2]>,
    /// Index ranges into `arena` for each contour.
    ranges: Vec<Range<usize>>,
    /// Hierarchy entries parallel to contours.
    hierarchy: Vec<HierarchyEntry>,
    /// Most-recent child `nbd` per border (parallel to `hierarchy`) for O(1) sibling append.
    last_child: Vec<i32>,
    /// Outer/hole classification for each border.
    border_types: Vec<BorderType>,
}

impl WorkBuffers {
    fn new() -> Self {
        Self {
            img: Vec::new(),
            arena: Vec::new(),
            ranges: Vec::new(),
            hierarchy: Vec::new(),
            last_child: Vec::new(),
            border_types: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.arena.clear();
        self.ranges.clear();
        self.hierarchy.clear();
        self.last_child.clear();
        self.border_types.clear();
    }
}

/// Reusable executor for running `find_contours` on successive frames.
///
/// All working buffers are reused across calls, retaining their capacity so the
/// OS allocator is not touched after the first warm-up frame. This makes it ideal
/// for video processing or repeatedly analyzing images of similar size.
///
/// # Example
///
/// ```rust
/// # use kornia_image::{Image, ImageSize};
/// # use kornia_imgproc::contours::{FindContoursExecutor, RetrievalMode, ContourApproximationMode};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut executor = FindContoursExecutor::new();
/// # let size = ImageSize { width: 10, height: 10 };
/// # let img = Image::<u8, 1>::from_size_val(size, 0)?;
/// # let img2 = Image::<u8, 1>::from_size_val(size, 0)?;
///
/// // Process multiple images with reused buffers
/// let result1 = executor.find_contours(&img, RetrievalMode::List, ContourApproximationMode::Simple)?;
/// let result2 = executor.find_contours(&img2, RetrievalMode::List, ContourApproximationMode::Simple)?;
/// # Ok(())
/// # }
/// ```
///
/// # Thread Safety
///
/// `FindContoursExecutor` is [`Send`] but not [`Sync`]. For multi-threaded use,
/// create one executor per thread.
pub struct FindContoursExecutor {
    buffers: WorkBuffers,
}

impl FindContoursExecutor {
    /// Create a new executor with empty internal buffers.
    pub fn new() -> Self {
        Self {
            buffers: WorkBuffers::new(),
        }
    }

    /// Find contours in a binary image, reusing internal buffers.
    ///
    /// # Arguments
    ///
    /// * `src` - Single-channel binary image. Any non-zero pixel is treated as foreground.
    /// * `mode` - Controls which contours are returned and whether hierarchy is built.
    /// * `method` - Controls how contour points are stored.
    ///
    /// # Errors
    ///
    /// Returns [`ContoursError::NbdOverflow`] if the image contains more than `i16::MAX`
    /// distinct borders.
    pub fn find_contours(
        &mut self,
        src: &Image<u8, 1>,
        mode: RetrievalMode,
        method: ContourApproximationMode,
    ) -> Result<ContoursResult, ContoursError> {
        self.buffers.clear();
        self.execute(src, mode, method)
    }

    /// Run the algorithm and return a zero-copy view into the executor's buffers.
    /// **Skips the per-contour `Vec` allocation** that `find_contours` does — for
    /// images with many small contours (sparse noise, dense feature maps) this
    /// dominates the runtime. Use this when downstream code can consume slices.
    ///
    /// The view borrows from `self.buffers`; calling `find_contours*` again
    /// invalidates it (Rust's borrow checker enforces this).
    ///
    /// Note: `RetrievalMode` filtering (CCOMP/Tree-style hierarchy reshaping) is
    /// not applied here — only `External` and `List` modes return their natural
    /// arena layout. For `Ccomp`/`Tree` use `find_contours` (which post-processes).
    pub fn find_contours_view(
        &mut self,
        src: &Image<u8, 1>,
        mode: RetrievalMode,
        method: ContourApproximationMode,
    ) -> Result<ContoursView<'_>, ContoursError> {
        self.buffers.clear();
        self.execute_scan(src, mode, method)?;
        Ok(ContoursView {
            arena: &self.buffers.arena,
            ranges: &self.buffers.ranges,
            hierarchy: &self.buffers.hierarchy,
        })
    }

    fn execute(
        &mut self,
        src: &Image<u8, 1>,
        mode: RetrievalMode,
        method: ContourApproximationMode,
    ) -> Result<ContoursResult, ContoursError> {
        // Algorithm scan: fills self.buffers (arena, ranges, hierarchy, border_types).
        self.execute_scan(src, mode, method)?;

        // Collect per-contour owned Vecs. THIS IS THE EXPENSIVE STEP for sparse
        // images — N small mallocs + N memcpys. `find_contours_view` skips it.
        let raw_contours: Vec<Contour> = self
            .buffers
            .ranges
            .iter()
            .map(|r| self.buffers.arena[r.clone()].to_vec())
            .collect();

        Ok(Self::filter_by_mode(
            raw_contours,
            &self.buffers.hierarchy,
            &self.buffers.border_types,
            mode,
        ))
    }

    /// The actual Suzuki/Abe scan. Fills `self.buffers` but does not allocate
    /// per-contour owned vectors. Returns `Ok(())` on success.
    fn execute_scan(
        &mut self,
        src: &Image<u8, 1>,
        mode: RetrievalMode,
        method: ContourApproximationMode,
    ) -> Result<(), ContoursError> {
        let height = src.height();
        let width = src.width();
        let padded_w = width + 2;
        let padded_h = height + 2;
        let padded_n = padded_h * padded_w;

        if self.buffers.img.len() < padded_n {
            self.buffers.img.resize(padded_n, 0);
        }
        let img_slice = &mut self.buffers.img[..padded_n];
        // Only zero the padding (top + bottom rows + left + right columns) — the
        // interior gets fully overwritten by the binarize pass below. Saves the
        // largest single phase cost on simple-image fixtures (~17% of total at 1024²).
        // Top row + bottom row
        img_slice[..padded_w].fill(0);
        img_slice[(padded_n - padded_w)..].fill(0);
        // Left + right columns of every interior row
        for r in 1..(padded_h - 1) {
            let base = r * padded_w;
            img_slice[base] = 0;
            img_slice[base + padded_w - 1] = 0;
        }

        // parallel binarisation for large images to avoid thread-dispatch overhead
        let src_data = src.as_slice();
        let interior = &mut img_slice[padded_w..padded_w + height * padded_w];
        if width * height >= PARALLEL_THRESHOLD {
            interior
                .par_chunks_mut(padded_w)
                .enumerate()
                .for_each(|(r, dst_row)| {
                    let src_row = &src_data[r * width..(r + 1) * width];
                    binarize_row(src_row, &mut dst_row[1..=width]);
                });
        } else {
            for (r, dst_row) in interior.chunks_mut(padded_w).enumerate() {
                let src_row = &src_data[r * width..(r + 1) * width];
                binarize_row(src_row, &mut dst_row[1..=width]);
            }
        }

        let pw = padded_w as isize;
        let o8: [isize; 8] = [-1, -pw - 1, -pw, -pw + 1, 1, pw + 1, pw, pw - 1];
        let toff = TracerOffsets { o8 };

        let mut nbd: i16 = 1;
        let track_hierarchy = matches!(mode, RetrievalMode::CComp | RetrievalMode::Tree);
        self.buffers.hierarchy.push([-1, -1, -1, -1]);
        if track_hierarchy {
            self.buffers.last_child.push(-1);
        }
        // In Suzuki-Abe (1985), the image frame (nbd = 1) is a hole so top-level
        // outer borders become its children and link together as siblings.
        self.buffers.border_types.push(BorderType::Hole);

        let img_ptr = img_slice.as_mut_ptr();

        for r in 1..=height {
            // `lnbd` carries the unsigned NBD of the most-recently-crossed
            // border (for parent lookup).
            let mut lnbd: i16 = 1;
            // Cached EXTERNAL-skip predicate: are we currently inside an
            // outer's marked region. Updated only when the scan crosses a
            // marker (top of loop) or a trace finishes — so the per-event
            // skip check stays O(1).
            let mut lnbd_inside_outer: bool = false;
            let row_base = r * padded_w;
            let mut c = 1usize;

            'col: loop {
                if c > width {
                    break 'col;
                }

                // SAFETY: row_base + c is always in the interior of img_slice.
                let pixel = unsafe { *img_ptr.add(row_base + c) };

                // Marker crossing: pixel ≤ -2 (right edge) or pixel ≥ 2 (left
                // edge). Inside this branch |pixel| ≥ 2 by construction, so
                // `pixel > 0` is enough — the redundant `abs_nbd >= 2` check
                // is gone. In EXTERNAL mode every traced contour is an Outer
                // (Holes are skipped pre-trace), so the predicate only depends
                // on the marker's sign.
                if !(-1..=1).contains(&pixel) {
                    lnbd = pixel.unsigned_abs() as i16;
                    lnbd_inside_outer = pixel > 0;
                }

                // batch advance over zero runs
                if pixel == 0 {
                    c += 1;
                    // NEON: scan 8 i16 lanes per iteration for the next
                    // non-zero (compare with zero, bit-scan-forward to find
                    // the first transition). ~2× the SWAR throughput
                    // (8 lanes vs 4) on aarch64.
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let zero = vdupq_n_s16(0);
                        while c + 8 <= width {
                            let v = vld1q_s16(img_ptr.add(row_base + c) as *const i16);
                            let eq_zero = vceqq_s16(v, zero); // 0xFFFF where == 0
                                                              // Cast to u8 narrow-down: top byte of each u16 → bit per lane
                            let narrowed = vshrn_n_u16(eq_zero, 8); // uint8x8_t
                            let bits = vreinterpret_u64_u8(narrowed);
                            let bits_u64: u64 = vget_lane_u64(bits, 0);
                            // bits_u64: byte[i] = 0xFF iff lane i == 0; we want
                            // first lane where it ISN'T 0xFF (i.e. != zero).
                            // Invert and find first non-zero byte.
                            let inv = !bits_u64;
                            if inv != 0 {
                                let first = inv.trailing_zeros() / 8;
                                c += first as usize;
                                break;
                            }
                            c += 8;
                        }
                    }
                    // Scalar fallback / tail
                    while c <= width && unsafe { *img_ptr.add(row_base + c) } == 0 {
                        c += 1;
                    }
                    continue 'col;
                }

                let idx = row_base + c;
                // SAFETY: idx - 1 and idx + 1 are within the padded row bounds because
                // 1 <= c <= width, so idx - 1 >= row_base and idx + 1 < row_base + padded_w
                let left = unsafe { *img_ptr.add(idx - 1) };
                let right = unsafe { *img_ptr.add(idx + 1) };

                let is_outer = (pixel == 1) & (left == 0);
                let is_hole = (pixel >= 1) & (right == 0) & !is_outer;

                if is_outer || is_hole {
                    // EXTERNAL fast path: skip the trace if this start would
                    // be discarded by EXTERNAL semantics anyway — holes
                    // (always discarded) and outers nested inside another
                    // outer (also discarded). The scan keeps going so the
                    // *next* start that's a true top-level outer can fire.
                    if matches!(mode, RetrievalMode::External) && (is_hole || lnbd_inside_outer) {
                        c += 1;
                        continue 'col;
                    }

                    if nbd == i16::MAX {
                        return Err(ContoursError::NbdOverflow);
                    }
                    nbd += 1;

                    let border_type = if is_outer {
                        BorderType::Outer
                    } else {
                        BorderType::Hole
                    };
                    let parent = if track_hierarchy || matches!(mode, RetrievalMode::External) {
                        Self::determine_parent(
                            lnbd as i32,
                            border_type,
                            &self.buffers.hierarchy,
                            &self.buffers.border_types,
                        )
                    } else {
                        -1
                    };
                    let ts = TracerStart {
                        idx,
                        row: r as i32,
                        col: c as i32,
                        nbd,
                        method,
                    };

                    // Specialise the trace on `is_outer` via const generic
                    // so the compiler emits two specialised instances and
                    // the IS_OUTER branch constant-folds out of the hot
                    // 8-conn neighbor scan inside the trace.
                    let range = if is_outer {
                        Self::trace_border::<true>(img_ptr, ts, &toff, &mut self.buffers.arena)
                    } else {
                        Self::trace_border::<false>(img_ptr, ts, &toff, &mut self.buffers.arena)
                    };
                    let hier_entry = if track_hierarchy {
                        let entry = Self::update_hierarchy(
                            &mut self.buffers.hierarchy,
                            &mut self.buffers.last_child,
                            nbd as usize,
                            parent,
                        );
                        self.buffers.last_child.push(-1);
                        entry
                    } else {
                        // External only checks `h[3] <= 1` and List discards hierarchy;
                        // skipping sibling/child linking avoids `last_child` updates and
                        // non-local `hierarchy` writes on sparse/dense inputs.
                        [-1, -1, -1, parent]
                    };
                    self.buffers.hierarchy.push(hier_entry);
                    self.buffers.border_types.push(border_type);
                    self.buffers.ranges.push(range);
                    lnbd = nbd;
                    // Refresh the cached EXTERNAL-skip predicate after the
                    // trace marked the start cell ±nbd. No border_types
                    // lookup needed because only outers reach this branch.
                    let val_at_idx = unsafe { *img_ptr.add(idx) };
                    lnbd_inside_outer = val_at_idx > 0 && is_outer;
                } else if pixel == 1 {
                    // Interior 1-pixel: NEON-skip whole chunks of all-1s.
                    // For chunks with any non-1 lane, fall through to the
                    // existing scalar SWAR which has the correct hole-start
                    // back-up handling at chunk boundaries.
                    c += 1;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let one = vdupq_n_s16(1);
                        while c + 8 <= width {
                            let v = vld1q_s16(img_ptr.add(row_base + c) as *const i16);
                            let eq_one = vceqq_s16(v, one);
                            // All lanes equal to 1 iff vminvq_u16(eq_one) == 0xFFFF
                            if vminvq_u16(eq_one) != 0xFFFF {
                                break;
                            }
                            // Also need to check that the NEXT pixel (c+8) isn't 0,
                            // because then c+7 would be a hole-start candidate.
                            let right_peek = *img_ptr.add(row_base + c + 8);
                            if right_peek == 0 {
                                c += 7; // step to c+7, which is the candidate
                                break;
                            }
                            c += 8;
                        }
                    }
                    // Scalar SWAR for the partial-chunk tail (preserves the
                    // existing right-peek hole-start back-up).
                    while c + 4 <= width {
                        let word =
                            unsafe { (img_ptr.add(row_base + c) as *const u64).read_unaligned() };
                        if word != u64::from_ne_bytes([1, 0, 1, 0, 1, 0, 1, 0]) {
                            break;
                        }
                        let right_peek = unsafe { *img_ptr.add(row_base + c + 4) };
                        if right_peek == 0 {
                            c += 3;
                            break;
                        }
                        c += 4;
                    }
                    continue 'col;
                } else {
                    // Marker pixel — top-of-loop already updated lnbd/lnbd_pos.
                }

                c += 1;
            }
        }

        // No post-trace reversal: `trace_border` emits points in CCW-for-outer
        // order natively given its direction encoding.

        // Suppress "unused mode" warning — actual filter happens in execute().
        let _ = mode;

        Ok(())
    }

    // Determine parent of a newly detected border per Suzuki-Abe rules
    #[inline(always)]
    fn determine_parent(
        lnbd: i32,
        border_type: BorderType,
        hierarchy: &[HierarchyEntry],
        border_types: &[BorderType],
    ) -> i32 {
        let lnbd_idx = (lnbd - 1) as usize;
        debug_assert!(
            lnbd_idx < hierarchy.len(),
            "lnbd={lnbd} yields out-of-bounds index; hierarchy has {} entries",
            hierarchy.len()
        );
        if lnbd_idx >= hierarchy.len() {
            return -1;
        }
        match (border_type, border_types[lnbd_idx]) {
            (BorderType::Outer, BorderType::Hole) | (BorderType::Hole, BorderType::Outer) => lnbd,
            (BorderType::Outer, BorderType::Outer) | (BorderType::Hole, BorderType::Hole) => {
                hierarchy[lnbd_idx][3]
            }
        }
    }

    /// Trace one contour using the Suzuki/Abe border-following algorithm.
    ///
    /// Direction encoding is the CCW-incrementing layout
    /// (0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE). Output points are
    /// in image coords `[col-1, row-1]` (subtracting the 1-pixel padding).
    /// Output is in CCW-for-outer order natively, so no post-process
    /// reversal is needed in `execute_scan`.
    ///
    /// Marking convention (the wrap-detection rule that distinguishes left
    /// edges from right edges):
    /// - `(unsigned)(s - 1) < (unsigned)s_end`  →  mark `-nbd` (right edge)
    /// - else if pixel was raw `1`              →  mark `+nbd` (left edge)
    ///
    /// `IS_OUTER` is a const generic so the compiler emits a specialised
    /// instance per branch; the initial `s_end = IS_OUTER ? 4 : 0`
    /// constant-folds away in each instance. Outer traces start scanning
    /// from direction 4 (W); hole traces from direction 0 (E).
    #[inline(always)]
    fn trace_border<const IS_OUTER: bool>(
        img: *mut i16,
        ts: TracerStart,
        _toff: &TracerOffsets,
        arena: &mut Vec<[i32; 2]>,
    ) -> Range<usize> {
        let TracerStart {
            idx: start_idx,
            row: start_row,
            col: start_col,
            nbd,
            method,
        } = ts;
        let arena_start = arena.len();

        // Padded-buffer step (= padded_w). Recovered from `_toff.o8`'s "N"
        // entry: dir 2 in the offset table is N = -padded_w. The caller
        // already builds `_toff`; deriving here avoids an extra parameter.
        let pw: isize = -_toff.o8[2];

        // 8 directions duplicated to 16 so the forward scan can
        // pre-increment without modulo, masking with `& 7` after.
        let deltas: [isize; 16] = [
            1,
            -pw + 1,
            -pw,
            -pw - 1,
            -1,
            pw - 1,
            pw,
            pw + 1,
            1,
            -pw + 1,
            -pw,
            -pw - 1,
            -1,
            pw - 1,
            pw,
            pw + 1,
        ];
        // Pixel (dx, dy) per direction (parallel to `deltas` modulo the
        // padded stride): used to advance the emitted point.
        const CODE_DX: [i32; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
        const CODE_DY: [i32; 8] = [0, -1, -1, -1, 0, 1, 1, 1];

        let i0_idx = start_idx;
        // pt = (col-1, row-1) in image coords
        let mut pt_x: i32 = start_col - 1;
        let mut pt_y: i32 = start_row - 1;

        // Initial scan direction: outers start at W (4), holes at E (0).
        let mut s_end: i32 = if IS_OUTER { 4 } else { 0 };
        let mut s: i32 = s_end;
        let mut i1_idx: usize;

        // Backward scan to find first non-zero neighbor
        loop {
            s = (s - 1) & 7;
            i1_idx = (i0_idx as isize + deltas[s as usize]) as usize;
            if unsafe { *img.add(i1_idx) } != 0 || s == s_end {
                break;
            }
        }

        if s == s_end {
            // Single-pixel domain — mark -nbd, emit start, return.
            unsafe { *img.add(i0_idx) = -nbd };
            arena.push([pt_x, pt_y]);
            return arena_start..arena.len();
        }

        // Main border-following loop
        let mut i3_idx = i0_idx;
        let mut prev_s: i32 = s ^ 4;

        loop {
            s_end = s;

            // Forward scan: increment s through deltas[8..16] (the
            // duplicate copy lets us scan past 7 without modulo, then
            // mask once at the end).
            let mut new_s = s;
            let mut i4_idx: usize = 0;
            while new_s < 15 {
                new_s += 1;
                let nb = (i3_idx as isize + deltas[new_s as usize]) as usize;
                if unsafe { *img.add(nb) } != 0 {
                    i4_idx = nb;
                    break;
                }
            }
            s = new_s & 7;

            // Wrap-detection marking: -nbd if the forward scan wrapped
            // through direction 0 to find the next neighbour, else +nbd
            // when the cell was still raw (= 1).
            let cur = unsafe { *img.add(i3_idx) };
            if ((s - 1) as u32) < (s_end as u32) {
                unsafe { *img.add(i3_idx) = -nbd };
            } else if cur == 1 {
                unsafe { *img.add(i3_idx) = nbd };
            }

            // Emission: SIMPLE only on direction change; NONE on every step.
            match method {
                ContourApproximationMode::None => {
                    arena.push([pt_x, pt_y]);
                }
                ContourApproximationMode::Simple => {
                    if s != prev_s {
                        arena.push([pt_x, pt_y]);
                        prev_s = s;
                    }
                }
            }

            // Advance pt
            pt_x += CODE_DX[s as usize];
            pt_y += CODE_DY[s as usize];

            // Halt: i4 == i0 && i3 == i1
            if i4_idx == i0_idx && i3_idx == i1_idx {
                break;
            }

            i3_idx = i4_idx;
            s = (s + 4) & 7;
        }

        arena_start..arena.len()
    }

    // Update hierarchy tree to insert new border with given parent in O(1)
    #[inline(always)]
    fn update_hierarchy(
        hierarchy: &mut [HierarchyEntry],
        last_child: &mut [i32],
        nbd: usize,
        parent: i32,
    ) -> HierarchyEntry {
        let mut entry = [-1i32, -1, -1, parent];
        if parent >= 0 {
            let pidx = (parent - 1) as usize;
            debug_assert!(
                pidx < hierarchy.len(),
                "parent={parent} yields out-of-bounds pidx; hierarchy has {} entries",
                hierarchy.len()
            );
            if pidx < hierarchy.len() {
                if hierarchy[pidx][2] == -1 {
                    hierarchy[pidx][2] = nbd as i32;
                } else {
                    let sib = last_child[pidx] as usize;
                    debug_assert!(sib >= 1 && sib - 1 < hierarchy.len());
                    hierarchy[sib - 1][0] = nbd as i32;
                    entry[1] = sib as i32;
                }
                last_child[pidx] = nbd as i32;
            }
        }
        entry
    }

    // Resolve fallback hole parents and remap raw nbd labels (>= 2) to 0-based contour indices.
    fn build_tree_hierarchy(
        hierarchy: &[HierarchyEntry],
        border_types: &[BorderType],
    ) -> Vec<HierarchyEntry> {
        let mut fh: Vec<HierarchyEntry> = hierarchy[1..].to_vec();

        // Fallback parent resolution for any hole that ended up pointing at the frame.
        for i in 0..fh.len() {
            if fh[i][3] <= 1 && matches!(border_types[i + 1], BorderType::Hole) {
                let nbd = (i + 2) as i32;
                let prev = fh[i][1];
                let next = fh[i][0];
                if prev >= 2 {
                    fh[(prev - 2) as usize][0] = next;
                }
                if next >= 2 {
                    fh[(next - 2) as usize][1] = prev;
                }
                fh[i][0] = -1;
                fh[i][1] = -1;

                if let Some(parent_idx) = (0..i)
                    .rev()
                    .find(|&j| matches!(border_types[j + 1], BorderType::Outer))
                {
                    fh[i][3] = (parent_idx + 2) as i32;
                    if fh[parent_idx][2] == -1 {
                        fh[parent_idx][2] = nbd;
                    } else {
                        let mut sib = fh[parent_idx][2];
                        while fh[(sib - 2) as usize][0] != -1 {
                            sib = fh[(sib - 2) as usize][0];
                        }
                        fh[(sib - 2) as usize][0] = nbd;
                        fh[i][1] = sib;
                    }
                } else {
                    fh[i][3] = -1;
                }
            }
        }

        // Remap from nbd labels (>= 2) to 0-based contour indices (>= 0); frame label 1 becomes -1.
        for entry in fh.iter_mut() {
            for field in entry.iter_mut() {
                *field = if *field >= 2 { *field - 2 } else { -1 };
            }
        }
        fh
    }

    // Filter hierarchy and contours according to the requested retrieval mode
    fn filter_by_mode(
        contours: Vec<Contour>,
        hierarchy: &[HierarchyEntry],
        border_types: &[BorderType],
        mode: RetrievalMode,
    ) -> ContoursResult {
        match mode {
            RetrievalMode::External => {
                let mut fc = Vec::new();
                let mut fh = Vec::new();
                let indices: Vec<usize> = hierarchy
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter(|(i, h)| matches!(border_types[*i], BorderType::Outer) && h[3] <= 1)
                    .map(|(i, _)| i - 1)
                    .collect();

                // contours is indexed as contours[nbd-2] = contours[hierarchy_i - 1]
                let mut contours = contours;
                for idx in &indices {
                    fc.push(std::mem::take(&mut contours[*idx]));
                    fh.push([-1i32, -1, -1, -1]);
                }
                ContoursResult {
                    contours: fc,
                    hierarchy: fh,
                }
            }
            RetrievalMode::List => {
                let fh = vec![[-1i32, -1, -1, -1]; contours.len()];
                ContoursResult {
                    contours,
                    hierarchy: fh,
                }
            }
            RetrievalMode::CComp => {
                let mut fh = Self::build_tree_hierarchy(hierarchy, border_types);

                // Two-level RETR_CCOMP hierarchy: every outer contour moves to top level
                // (linked as siblings), and holes keep only their enclosing outer parent.
                let mut prev_outer: Option<usize> = None;
                for i in 0..fh.len() {
                    match border_types[i + 1] {
                        BorderType::Hole => {
                            fh[i][2] = -1;
                        }
                        BorderType::Outer => {
                            fh[i][0] = -1;
                            fh[i][1] = -1;
                            fh[i][3] = -1;
                            if let Some(prev) = prev_outer {
                                fh[prev][0] = i as i32;
                                fh[i][1] = prev as i32;
                            }
                            prev_outer = Some(i);
                        }
                    }
                }

                ContoursResult {
                    contours,
                    hierarchy: fh,
                }
            }
            RetrievalMode::Tree => {
                let fh = Self::build_tree_hierarchy(hierarchy, border_types);
                ContoursResult {
                    contours,
                    hierarchy: fh,
                }
            }
        }
    }
}

impl Default for FindContoursExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// Binarize one row of u8 source pixels into i16 destination row of 0s and 1s.
/// On aarch64 uses NEON to process 16 pixels per iteration; scalar fallback elsewhere.
#[inline]
fn binarize_row(src: &[u8], dst: &mut [i16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            use std::arch::aarch64::*;
            let n = src.len();
            let mut i = 0;
            let zero_u8 = vdupq_n_u8(0);
            let one_u8 = vdupq_n_u8(1);
            while i + 16 <= n {
                // Load 16 u8 source pixels
                let v = vld1q_u8(src.as_ptr().add(i));
                // mask = (v != 0) as 0xFF or 0x00 per byte
                let eq_zero = vceqq_u8(v, zero_u8);
                let nonzero_mask = vmvnq_u8(eq_zero); // 0xFF where != 0
                let bits = vandq_u8(nonzero_mask, one_u8); // 0 or 1 per byte
                                                           // Widen low 8 bytes to u16x8, then high 8 bytes — store as i16
                let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bits)));
                let hi = vreinterpretq_s16_u16(vmovl_high_u8(bits));
                vst1q_s16(dst.as_mut_ptr().add(i), lo);
                vst1q_s16(dst.as_mut_ptr().add(i + 8), hi);
                i += 16;
            }
            // Tail
            for j in i..n {
                *dst.get_unchecked_mut(j) = (*src.get_unchecked(j) != 0) as i16;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (s != 0) as i16;
    }
}

// Compile-time assertion: FindContoursExecutor is Send
const _: () = {
    fn assert_send<T: Send>() {}
    let _ = assert_send::<FindContoursExecutor>;
};

/// Convenience API for finding contours without reusing buffers.
///
/// Allocates fresh buffers on each call. For processing multiple images, use [`FindContoursExecutor`].
///
/// # Arguments
///
/// * `src` - Single-channel binary image. Any non-zero pixel is treated as foreground.
/// * `mode` - Controls which contours are returned and whether hierarchy is built.
/// * `method` - Controls how contour points are stored.
///
/// # Errors
///
/// Returns [`ContoursError::NbdOverflow`] if the image contains more than `i16::MAX`
/// distinct borders.
///
/// # Example
///
/// ```rust
/// # use kornia_image::{Image, ImageSize};
/// # use kornia_imgproc::contours::{find_contours, RetrievalMode, ContourApproximationMode};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let size = ImageSize { width: 10, height: 10 };
/// # let img = Image::<u8, 1>::from_size_val(size, 0)?;
/// let result = find_contours(&img, RetrievalMode::External, ContourApproximationMode::Simple)?;
/// println!("Found {} contours", result.contours.len());
/// # Ok(())
/// # }
/// ```
pub fn find_contours(
    src: &Image<u8, 1>,
    mode: RetrievalMode,
    method: ContourApproximationMode,
) -> Result<ContoursResult, ContoursError> {
    let mut executor = FindContoursExecutor::new();
    executor.find_contours(src, mode, method)
}
#[cfg(test)]
mod tests {
    use super::*;

    use kornia_tensor::{Tensor3, TensorError};

    fn make_img(w: usize, h: usize, data: Vec<u8>) -> Result<Image<u8, 1>, TensorError> {
        let tensor = Tensor3::from_shape_vec([h, w, 1], data)?;
        Ok(Image(tensor))
    }

    /// 3x3 filled square: 8 border pixels, None approx keeps all
    #[test]
    fn test_simple_square_no_approx() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            5,
            5,
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(r.contours.len(), 1);
        assert_eq!(r.contours[0].len(), 8);
        Ok(())
    }

    /// Simple approx collapses the same square to its 4 corners
    #[test]
    fn test_simple_square_simple_approx() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            5,
            5,
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(r.contours.len(), 1);
        assert_eq!(r.contours[0].len(), 4);
        Ok(())
    }

    /// The 4 corners of a 3x3 square must be the pixels at (1,1),(3,1),(3,3),(1,3)
    #[test]
    fn test_simple_square_corner_coordinates() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            5,
            5,
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        let pts = &r.contours[0];

        for &[x, y] in pts {
            assert!(
                (1..=3).contains(&x) && (1..=3).contains(&y),
                "point [{x},{y}] outside square"
            );
        }

        assert!(pts.contains(&[1, 1]), "missing top-left corner");
        assert!(pts.contains(&[3, 3]), "missing bottom-right corner");
        Ok(())
    }

    /// Isolated single pixel: 1-point contour at the exact pixel coordinate
    #[test]
    fn test_isolated_pixel_coordinates() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(3, 3, vec![0, 0, 0, 0, 1, 0, 0, 0, 0])?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(r.contours.len(), 1);
        assert_eq!(r.contours[0], vec![[1, 1]]);
        Ok(())
    }

    /// Simple approx on a horizontal strip produces fewer points than None
    #[test]
    fn test_simple_approx_fewer_points_than_none() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            9,
            3,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let none = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        let simp = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        assert!(none.contours[0].len() > simp.contours[0].len());
        assert!(simp.contours[0].len() >= 2);
        Ok(())
    }

    /// Hollow square: External sees only the outer ring; List sees outer + hole
    #[test]
    fn test_hollow_square_external_vs_list() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            6,
            6,
            vec![
                0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1,
                1, 0, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let ext = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(ext.contours.len(), 1);
        let list = find_contours(&img, RetrievalMode::List, ContourApproximationMode::Simple)?;
        assert_eq!(list.contours.len(), 2);
        Ok(())
    }

    /// Hollow square with CComp: hole contour must have a valid parent index
    #[test]
    fn test_hollow_square_ccomp_hierarchy() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            6,
            6,
            vec![
                0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1,
                1, 0, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let r = find_contours(&img, RetrievalMode::CComp, ContourApproximationMode::Simple)?;
        assert_eq!(r.contours.len(), 2, "CComp should return both contours");
        assert!(
            r.hierarchy.iter().any(|h| h[3] >= 0),
            "hole must have a parent"
        );
        Ok(())
    }

    /// Outer ring + hole + inner square: verifies all four retrieval modes simultaneously
    #[test]
    fn test_all_retrieval_modes_nested_image() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            8,
            8,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
                1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0,
                0, 0, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let ext = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        let list = find_contours(&img, RetrievalMode::List, ContourApproximationMode::Simple)?;
        let ccomp = find_contours(&img, RetrievalMode::CComp, ContourApproximationMode::Simple)?;
        let tree = find_contours(&img, RetrievalMode::Tree, ContourApproximationMode::Simple)?;

        assert_eq!(ext.contours.len(), 1, "External: outermost only");
        assert_eq!(list.contours.len(), 3, "List: all 3");
        assert_eq!(ccomp.contours.len(), 3, "CComp: all 3");
        assert_eq!(tree.contours.len(), 3, "Tree: all 3");

        assert!(list.hierarchy.iter().all(|h| *h == [-1, -1, -1, -1]));

        assert_eq!(ccomp.hierarchy.len(), 3);
        assert_eq!(tree.hierarchy.len(), 3);
        assert!(ccomp.hierarchy.iter().any(|h| h[3] >= 0));
        Ok(())
    }

    /// All-zero image: no contours and empty hierarchy
    #[test]
    fn test_all_zeros_no_contours() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(10, 10, vec![0u8; 100])?;
        let r = find_contours(&img, RetrievalMode::List, ContourApproximationMode::None)?;
        assert!(r.contours.is_empty());
        assert!(r.hierarchy.is_empty());
        Ok(())
    }

    /// 1x1 foreground image: 1 contour with the single point at (0,0)
    #[test]
    fn test_single_pixel_image() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(1, 1, vec![1])?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(r.contours.len(), 1);
        assert_eq!(r.contours[0], vec![[0, 0]]);
        Ok(())
    }

    /// 48x48 block inside a 64x64 image: the all-1 SWAR skip must not miss the
    /// outer contour, Perimeter of a 48x48 block = 4 x 47 = 188 pixels
    #[test]
    fn test_large_filled_block_swar_all_ones_path() -> Result<(), Box<dyn std::error::Error>> {
        const S: usize = 64;
        let mut data = vec![0u8; S * S];
        for r in 8..56 {
            for c in 8..56 {
                data[r * S + c] = 1;
            }
        }
        let img = make_img(S, S, data)?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(r.contours.len(), 1, "exactly one outer contour");
        assert_eq!(r.contours[0].len(), 4 * 47, "perimeter of 48x48 block");
        Ok(())
    }

    /// 199-zero prefix then one foreground pixel: exercises the zero-skip SWAR path
    #[test]
    fn test_long_zero_run_swar_zero_skip_path() -> Result<(), Box<dyn std::error::Error>> {
        let mut data = vec![0u8; 400];
        data[200] = 1;
        let img = make_img(400, 1, data)?;
        let r = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(r.contours.len(), 1);
        assert_eq!(r.contours[0], vec![[200, 0]]);
        Ok(())
    }

    /// Executor run on two *different* images back-to-back must return correct
    /// results for both, catches buffer-reuse bugs where stale data from the
    /// first call pollutes the second.
    #[test]
    fn test_executor_different_images_back_to_back() -> Result<(), Box<dyn std::error::Error>> {
        let img_a = make_img(3, 3, vec![0, 0, 0, 0, 1, 0, 0, 0, 0])?; // single pixel
        let img_b = make_img(
            5,
            5,
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0,
            ],
        )?; // 3x3 square
        let mut exec = FindContoursExecutor::new();
        let ra = exec.find_contours(
            &img_a,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        let rb = exec.find_contours(
            &img_b,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        assert_eq!(ra.contours.len(), 1);
        assert_eq!(ra.contours[0], vec![[1, 1]], "first call: single pixel");
        assert_eq!(rb.contours.len(), 1);
        assert_eq!(rb.contours[0].len(), 8, "second call: 3x3 square perimeter");
        Ok(())
    }

    /// Simple approx on an L-shaped contour: direction changes at the corner
    /// must be emitted, straight runs must be suppressed.
    /// L-shape (4 wide, 3 tall, bottom-right 2x2 missing):
    ///   . . . . . .
    ///   . 1 . . . .
    ///   . 1 . . . .
    ///   . 1 1 1 . .
    ///   . . . . . .
    #[test]
    fn test_simple_approx_l_shape() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            5,
            4,
            vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0],
        )?;
        let none = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::None,
        )?;
        let simp = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;

        assert!(
            simp.contours[0].len() < none.contours[0].len(),
            "Simple should compress straight runs"
        );

        assert!(
            simp.contours[0].contains(&[1, 3]),
            "corner pixel missing from Simple contour"
        );
        Ok(())
    }

    /// Hierarchy link fields must be 0-based indices into the contours vec, not
    /// raw nbd labels. Verifies both Tree and CComp modes.
    #[test]
    fn test_hierarchy_indices_are_zero_based() -> Result<(), Box<dyn std::error::Error>> {
        // Hollow square: outer border is contour 0, hole is contour 1.
        let img = make_img(
            6,
            6,
            vec![
                0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1,
                1, 0, 0, 0, 0, 0, 0, 0,
            ],
        )?;
        let tree = find_contours(&img, RetrievalMode::Tree, ContourApproximationMode::Simple)?;
        assert_eq!(tree.contours.len(), 2);

        let hole = tree
            .hierarchy
            .iter()
            .find(|h| h[3] >= 0)
            .ok_or(ContoursError::NbdOverflow)?;
        assert_eq!(hole[3], 0, "Tree: parent must be 0-based contour index");

        let ccomp = find_contours(&img, RetrievalMode::CComp, ContourApproximationMode::Simple)?;
        let hole = ccomp
            .hierarchy
            .iter()
            .find(|h| h[3] >= 0)
            .ok_or(ContoursError::NbdOverflow)?;
        assert_eq!(hole[3], 0, "CComp: parent must be 0-based contour index");
        Ok(())
    }

    /// Four-level nesting (outer -> hole -> inner ring -> inner hole) must link
    /// each outer-inside-hole to the enclosing hole in Tree and re-root it in CComp.
    /// Expected `[next, prev, first_child, parent]` vectors are derived directly from
    /// Suzuki & Abe (1985) Table 1 (`Tree`) and OpenCV `RETR_CCOMP` two-level flattening.
    #[test]
    fn test_four_level_nested_hierarchy() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            10,
            10,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 0, 1, 1, 1, 1, 0, 1, 0, //
                0, 1, 0, 1, 0, 0, 1, 0, 1, 0, //
                0, 1, 0, 1, 0, 0, 1, 0, 1, 0, //
                0, 1, 0, 1, 1, 1, 1, 0, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            ],
        )?;

        let tree = find_contours(&img, RetrievalMode::Tree, ContourApproximationMode::Simple)?;
        assert_eq!(
            tree.hierarchy,
            vec![
                [-1, -1, 1, -1],
                [-1, -1, 2, 0],
                [-1, -1, 3, 1],
                [-1, -1, -1, 2],
            ]
        );

        let ccomp = find_contours(&img, RetrievalMode::CComp, ContourApproximationMode::Simple)?;
        assert_eq!(
            ccomp.hierarchy,
            vec![
                [2, -1, 1, -1],
                [-1, -1, -1, 0],
                [-1, 0, 3, -1],
                [-1, -1, -1, 2],
            ]
        );

        let ext = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(ext.contours.len(), 1);
        assert_eq!(ext.hierarchy, vec![[-1, -1, -1, -1]]);
        Ok(())
    }

    /// Top-level contours must link as siblings, and multiple outer contours inside
    /// a single hole must share that hole as parent in Tree and flatten cleanly in CComp.
    /// Expected `[next, prev, first_child, parent]` vectors match Suzuki & Abe (1985)
    /// Table 1 (`Tree`) and OpenCV `RETR_CCOMP` scan-order top-level re-linking.
    #[test]
    fn test_sibling_linking_top_level_and_inside_hole() -> Result<(), Box<dyn std::error::Error>> {
        let top_level = make_img(
            11,
            5,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
                0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, //
                0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, //
                0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, //
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            ],
        )?;
        let tree_top = find_contours(
            &top_level,
            RetrievalMode::Tree,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(tree_top.hierarchy, vec![[1, -1, -1, -1], [-1, 0, -1, -1]]);

        let ext_top = find_contours(
            &top_level,
            RetrievalMode::External,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(ext_top.contours.len(), 2);

        let two_in_hole = make_img(
            11,
            8,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, //
                0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            ],
        )?;
        let tree_nested = find_contours(
            &two_in_hole,
            RetrievalMode::Tree,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(
            tree_nested.hierarchy,
            vec![
                [-1, -1, 1, -1],
                [-1, -1, 2, 0],
                [3, -1, -1, 1],
                [-1, 2, -1, 1],
            ]
        );

        let ccomp_nested = find_contours(
            &two_in_hole,
            RetrievalMode::CComp,
            ContourApproximationMode::Simple,
        )?;
        assert_eq!(
            ccomp_nested.hierarchy,
            vec![
                [2, -1, 1, -1],
                [-1, -1, -1, 0],
                [3, 0, -1, -1],
                [-1, 2, -1, -1],
            ]
        );
        Ok(())
    }

    /// Two holes in one outer ring where the first hole contains an inner outer contour:
    /// CComp must preserve the hole-to-hole sibling link while clearing `first_child` on
    /// the first hole and re-rooting the inner outer contour to top level.
    /// Expected `[next, prev, first_child, parent]` vectors match Suzuki & Abe (1985)
    /// Table 1 (`Tree`) and OpenCV `RETR_CCOMP` two-level flattening.
    #[test]
    fn test_two_holes_with_inner_outer() -> Result<(), Box<dyn std::error::Error>> {
        let img = make_img(
            11,
            11,
            vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, //
                0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, //
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, //
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            ],
        )?;

        let tree = find_contours(&img, RetrievalMode::Tree, ContourApproximationMode::Simple)?;
        assert_eq!(
            tree.hierarchy,
            vec![
                [-1, -1, 1, -1],
                [3, -1, 2, 0],
                [-1, -1, -1, 1],
                [-1, 1, -1, 0],
            ]
        );

        let ccomp = find_contours(&img, RetrievalMode::CComp, ContourApproximationMode::Simple)?;
        assert_eq!(
            ccomp.hierarchy,
            vec![
                [2, -1, 1, -1],
                [3, -1, -1, 0],
                [-1, 0, -1, -1],
                [-1, 1, -1, 0],
            ]
        );
        Ok(())
    }
}
