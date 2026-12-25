use rayon::prelude::*;
use std::{cell::RefCell, f32::consts::PI, ops::ControlFlow};

use crate::{
    errors::AprilTagError,
    family::{TagFamily, TagFamilyKind},
    quad::Quad,
    utils::value_for_pixel,
};
use kornia_algebra::Mat3F32;
use kornia_image::Image;

/// Represents a model for grayscale interpolation using a quadratic surface.
/// The model fits a function of the form f(x, y) = c.x*x + c.y*y + c.z.
#[derive(Debug, Clone, PartialEq)]
struct GrayModel {
    /// The 3x3 matrix of accumulated quadratic terms.
    a: Mat3F32,
    /// The vector of accumulated linear terms.
    b: kornia_algebra::Vec3F32,
    /// The solved coefficients for the quadratic model.
    c: kornia_algebra::Vec3F32,
}

impl Default for GrayModel {
    fn default() -> Self {
        Self {
            a: Mat3F32::ZERO,
            b: kornia_algebra::Vec3F32::ZERO,
            c: kornia_algebra::Vec3F32::ZERO,
        }
    }
}

impl GrayModel {
    /// Adds a new data point (x, y, gray) to the quadratic model.
    fn add(&mut self, x: f32, y: f32, gray: f32) {
        // Update A matrix (symmetric)
        // [x^2  xy  x]
        // [xy   y^2 y]
        // [x    y   1]

        // Upper triangle element skipped to match legacy behavior
        // We use column-major indexing for Mat3F32
        // col 0: x^2, xy, x
        self.a.x_axis.x += x * x;
        self.a.x_axis.y += x * y;
        self.a.x_axis.z += x;

        // col 1: xy, y^2, y
        self.a.y_axis.y += y * y;
        self.a.y_axis.z += y;

        // col 2: x, y, 1
        self.a.z_axis.z += 1.0;

        // Update b vector
        // [x*gray, y*gray, gray]
        self.b.x += x * gray;
        self.b.y += y * gray;
        self.b.z += gray;
    }

    /// Solves the quadratic model to find the coefficients.
    fn solve(&mut self) -> Result<(), AprilTagError> {
        // Solve Ac = b for c.
        // A is symmetric positive definite (ideally).

        // We use the explicit inverse implementation to match legacy behavior exactly,
        // as the matrix can be ill-conditioned and substitution yields different results due to precision.

        if let Some(l) = kornia_algebra::linalg::cholesky::cholesky_3x3(&self.a) {
            // Use the explicit inverse solver from algebra which matches legacy behavior
            self.c = kornia_algebra::linalg::cholesky::cholesky_solve_3x3(&l, &self.b);
            Ok(())
        } else {
            // Matrix is undefined or not positive definite.
            self.c = kornia_algebra::Vec3F32::ZERO;
            Err(AprilTagError::GrayModelUnderdetermined)
        }
    }

    /// Interpolates the grayscale value at the given (x, y) using the solved coefficients.
    fn interpolate(&self, x: f32, y: f32) -> f32 {
        self.c.x * x + self.c.y * y + self.c.z
    }
}

/// Holds a pair of grayscale quadratic models for white and black regions.
#[derive(Debug, Default, PartialEq)]
pub struct GrayModelPair {
    white_model: GrayModel,
    black_model: GrayModel,
}

impl GrayModelPair {
    /// Creates a new `GrayModelPair` with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets both the white and black grayscale models to their initial state.
    pub fn reset(&mut self) {
        self.white_model.a = Mat3F32::ZERO;
        self.black_model.a = Mat3F32::ZERO;

        self.white_model.b = kornia_algebra::Vec3F32::ZERO;
        self.white_model.c = kornia_algebra::Vec3F32::ZERO;
        self.black_model.b = kornia_algebra::Vec3F32::ZERO;
        self.black_model.c = kornia_algebra::Vec3F32::ZERO;
    }
}

/// Represents an entry in the quick decode table for tag decoding.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct QuickDecodeEntry {
    /// The raw observed code from the image.
    pub rcode: usize,
    /// The decoded Tag ID.
    pub id: u16,
    /// The Hamming distance found (0, 1, 2, or 3).
    pub hamming: u8,
    /// Rotation
    pub rotation: u8,
}

/// A lookup table for fast Hamming distance decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct QuickDecode {
    /// Flattened storage for IDs.
    chunk_ids: [Vec<u16>; 4],

    /// Index lookup table.
    chunk_offsets: [Vec<u16>; 4],

    /// The number of bits to shift right to extract each chunk.
    shifts: [usize; 4],

    /// Bitmask to isolate the value of a single chunk.
    chunk_mask: usize,

    /// The maximum allowed Hamming distance.
    max_hamming: u32,
}

impl QuickDecode {
    /// Creates a new QuickDecode table.
    pub fn new(
        nbits: usize,
        valid_codes: &[usize],
        allowed_errors: u8,
    ) -> Result<Self, AprilTagError> {
        if valid_codes.len() > u16::MAX as usize {
            return Err(AprilTagError::TooManyCodes(valid_codes.len()));
        }

        if allowed_errors >= 4 {
            return Err(AprilTagError::InvalidAllowedErrors(allowed_errors));
        }

        let chunk_size = nbits.div_ceil(4);
        let capacity = 1 << chunk_size;
        let chunk_mask = capacity - 1;
        let shifts = [0, chunk_size, chunk_size * 2, chunk_size * 3];

        let mut offsets = [
            vec![0u16; capacity + 1],
            vec![0u16; capacity + 1],
            vec![0u16; capacity + 1],
            vec![0u16; capacity + 1],
        ];

        for &code in valid_codes {
            for i in 0..4 {
                let val = (code >> shifts[i]) & chunk_mask;
                offsets[i][val + 1] += 1;
            }
        }

        for offset in &mut offsets {
            for j in 0..capacity {
                offset[j + 1] += offset[j];
            }
        }

        let mut cursors = [
            offsets[0].clone(),
            offsets[1].clone(),
            offsets[2].clone(),
            offsets[3].clone(),
        ];

        let mut ids = [
            vec![0u16; valid_codes.len()],
            vec![0u16; valid_codes.len()],
            vec![0u16; valid_codes.len()],
            vec![0u16; valid_codes.len()],
        ];

        for (idx, &code) in valid_codes.iter().enumerate() {
            let id = idx as u16;
            for i in 0..4 {
                let val = (code >> shifts[i]) & chunk_mask;
                let write_pos = cursors[i][val] as usize;
                ids[i][write_pos] = id;
                cursors[i][val] += 1;
            }
        }

        Ok(Self {
            chunk_ids: ids,
            chunk_offsets: offsets,
            shifts,
            chunk_mask,
            max_hamming: allowed_errors as u32,
        })
    }

    /// Sets the maximum allowed Hamming distance for decoding.
    ///
    /// # Arguments
    ///
    /// * `max_hamming` - The maximum number of bit errors to tolerate (0-3).
    ///
    /// # Errors
    ///
    /// Returns `AprilTagError::InvalidAllowedErrors` if `max_hamming` is greater than 3.
    pub fn set_max_hamming(&mut self, max_hamming: u8) -> Result<(), AprilTagError> {
        if max_hamming > 3 {
            return Err(AprilTagError::InvalidAllowedErrors(max_hamming));
        }
        self.max_hamming = max_hamming as u32;
        Ok(())
    }

    /// Returns the current maximum allowed Hamming distance.
    pub fn max_hamming(&self) -> u8 {
        self.max_hamming as u8
    }

    /// Decodes an observed code using the quick decode table.
    ///
    /// # Arguments
    ///
    /// * `observed_code` - The code value to decode.
    /// * `valid_codes` - Slice of valid codes for the tag family.
    ///
    /// # Returns
    ///
    /// Returns `Some(QuickDecodeEntry)` if the code is found within `max_hamming`, or `None` otherwise.
    pub fn decode(&self, observed_code: usize, valid_codes: &[usize]) -> Option<QuickDecodeEntry> {
        // Closure to check Hamming distance
        let check = |id: u16| -> Option<u8> {
            let perfect = valid_codes[id as usize];
            let dist = (observed_code ^ perfect).count_ones();
            if dist <= self.max_hamming {
                Some(dist as u8)
            } else {
                None
            }
        };

        for i in 0..4 {
            let val = (observed_code >> self.shifts[i]) & self.chunk_mask;

            let start = self.chunk_offsets[i][val];
            let end = self.chunk_offsets[i][val + 1];
            let candidates = &self.chunk_ids[i][(start as usize)..(end as usize)];
            for &id in candidates {
                if let Some(dist) = check(id) {
                    return Some(QuickDecodeEntry {
                        rcode: observed_code,
                        id,
                        hamming: dist,
                        rotation: 0,
                    });
                }
            }
        }

        None
    }
}

/// Represents a detected tag in the image, including its family, ID, decoding quality, and geometric information.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Index of the tag family in the families slice (used for dedup).
    pub _family_idx: usize,
    /// Reference to the tag family this detection belongs to.
    pub tag_family_kind: TagFamilyKind,
    /// The decoded tag ID.
    pub id: u16,
    /// The Hamming distance of the detected code to the closest valid code.
    pub hamming: u8,
    /// The decision margin indicating the confidence of the detection.
    pub decision_margin: f32,
    /// The center point of the detected tag in image coordinates.
    pub center: kornia_algebra::Vec2F32,
    /// The quadrilateral representing the detected tag's corners in the image.
    pub quad: Quad,
}

impl Detection {
    /// Estimate the 6-DOF pose of this tag given camera intrinsics and tag size.
    ///
    /// The pose maps the tag frame to the camera frame. The tag frame is fixed to the printed
    /// tag: origin at the centre, and on an upright tag seen from the front, x to the right,
    /// y down and z away from the viewer. The rotation therefore follows a tag that is turned.
    ///
    /// The image points come from `quad.homography`, not from `quad.corners`, so editing
    /// `quad.corners` does not change the pose.
    ///
    /// # Arguments
    ///
    /// * `camera` — pinhole camera intrinsics (fx, fy, cx, cy).
    /// * `tag_size` — physical tag size in metric units (e.g., metres). The tag corners
    ///   in object space are placed at `±tag_size/2` on the X and Y axes.
    /// * `n_iters` — number of orthogonal-iteration refinement steps (default: 50).
    ///
    /// # Returns
    ///
    /// [`kornia_3d::pose::PlanarPosePair`] with `best` (lower reprojection error) and `second`,
    /// which is `Some` only when the runner-up is physically possible — usually it is not.
    pub fn estimate_pose(
        &self,
        camera: &kornia_3d::camera::PinholeCamera,
        tag_size: f64,
        n_iters: usize,
    ) -> Result<kornia_3d::pose::PlanarPosePair, kornia_3d::pose::PlanarPoseError> {
        use kornia_algebra::{Vec2F64, Vec3F64};
        let s = tag_size / 2.0;
        // Take the image points from the homography, which the decoder turned to follow the
        // tag. `Quad::corners` start at the top right of the image whichever way the tag is
        // turned, so pairing them with fixed tag corners would lose the turn.
        const TAG_CORNERS: [(f32, f32); 4] = [(1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)];
        let object_pts =
            TAG_CORNERS.map(|(x, y)| Vec3F64::new(f64::from(x) * s, f64::from(y) * s, 0.0));
        let image_pts = TAG_CORNERS.map(|(x, y)| {
            let p = self.quad.homography_project(x, y);
            Vec2F64::new(f64::from(p.x), f64::from(p.y))
        });
        kornia_3d::pose::estimate_planar_pose(&object_pts, &image_pts, camera, n_iters)
    }
}

/// Buffer used for storing intermediate values during the sharpening process.
#[derive(Debug, PartialEq, Clone)]
pub struct SharpeningBuffer {
    values: Vec<f32>,
    sharpened: Vec<f32>,
}

impl SharpeningBuffer {
    /// Creates a new `SharpeningBuffer` with the specified length.
    ///
    /// # Arguments
    ///
    /// * `len` - The length of the buffer arrays.
    ///
    /// # Returns
    ///
    /// A new `SharpeningBuffer` instance with allocated buffers of size `len`.
    pub fn new(len: usize) -> Self {
        Self {
            values: vec![0.0; len],
            sharpened: vec![0.0; len],
        }
    }

    /// Resets the buffer values to zero.
    pub fn reset(&mut self) {
        (0..self.values.len()).for_each(|i| {
            self.values[i] = 0.0;
            // No need to reset `sharpened` here as it is reset for every quad
        });
    }

    /// Resizes both internal buffers to `len` and zeroes `values`, reusing capacity.
    fn prepare(&mut self, len: usize) {
        self.values.clear();
        self.values.resize(len, 0.0);
        self.sharpened.resize(len, 0.0);
    }
}

thread_local! {
    static SHARPEN_WS: RefCell<SharpeningBuffer> = const {
        RefCell::new(SharpeningBuffer {
            values: Vec::new(),
            sharpened: Vec::new(),
        })
    };
}

/// Decodes tags from a grayscale image using detected quadrilaterals and configuration parameters.
///
/// # Arguments
///
/// * `src` - Reference to the grayscale source image.
/// * `quads` - Mutable slice of detected quadrilaterals to process.
/// * `tag_families` - Slice of pre-built tag family pairs.
/// * `refine_edges_enabled` - Edge refinement before decoding.
/// * `decode_sharpening` - Sharpening factor applied during decoding.
/// * `refine_edges_range` - The search range used for edge refinement.
///
/// # Returns
///
/// Returns a vector of `Detection` containing information about each successfully decoded tag.
pub fn decode_tags(
    src: &Image<u8, 1>,
    quads: &mut [Quad],
    tag_families: &[(TagFamilyKind, TagFamily)],
    refine_edges_enabled: bool,
    decode_sharpening: f32,
    refine_edges_range: f32,
) -> Vec<Detection> {
    quads
        .par_iter_mut()
        .flat_map_iter(|quad| {
            let mut detections: Vec<Detection> = Vec::new();

            // Match C's pipeline: refine edges first, then compute homography and decode.
            if refine_edges_enabled {
                refine_edges(src, quad, refine_edges_range);
            }

            if !quad.update_homographies() {
                return detections;
            }

            let mut gmp = GrayModelPair::new();

            SHARPEN_WS.with(|ws| {
                let mut sharpening_buffer = ws.borrow_mut();

                for (fidx, (kind, family)) in tag_families.iter().enumerate() {
                    if family.reversed_border != quad.reversed_border {
                        continue;
                    }

                    gmp.reset();
                    let mut entry = QuickDecodeEntry::default();

                    let decision_margin = quad_decode(
                        src,
                        family,
                        quad,
                        decode_sharpening,
                        &mut entry,
                        &mut gmp,
                        &mut sharpening_buffer,
                    );
                    if let Some(decision_margin) = decision_margin
                        && decision_margin >= 0.0
                        && entry.hamming < u8::MAX
                    {
                        let theta = entry.rotation as f32 * PI / 2.0;
                        let c = theta.cos();
                        let s = theta.sin();
                        let r = Mat3F32::from_cols_array(&[c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]);
                        // Rotate a per-detection copy — mutating the shared `quad` in
                        // place would leave its homography rotated for the remaining tag
                        // families tried against this same quad, corrupting their decodes.
                        let mut det_quad = quad.clone();
                        det_quad.homography = quad.homography * r;
                        let center = det_quad.homography_project(0.0, 0.0);

                        detections.push(Detection {
                            _family_idx: fidx,
                            tag_family_kind: kind.clone(),
                            id: entry.id,
                            hamming: entry.hamming,
                            decision_margin,
                            center,
                            quad: det_quad,
                        });
                    }
                }
            });

            detections
        })
        .collect()
}

/// Deduplicates detections, keeping the best (lowest hamming, then highest
/// margin) per cluster of **spatially overlapping** detections that share
/// `(family_idx, id)`. Repeated ids at distinct locations all survive —
/// mirrors C `apriltag_detect`'s reconcile step ("allow non-overlapping
/// duplicate detections"), with a center-distance approximation of C's exact
/// polygon-overlap test (see PARITY.md, D6).
pub fn dedup_detections(all: Vec<Detection>) -> Vec<Detection> {
    // O(n²) over the per-frame detection count, which is small.
    let mut kept: Vec<Detection> = Vec::with_capacity(all.len());
    for det in all {
        match kept.iter_mut().find(|prev| is_duplicate(prev, &det)) {
            Some(prev) => {
                if det.hamming < prev.hamming
                    || (det.hamming == prev.hamming && det.decision_margin > prev.decision_margin)
                {
                    *prev = det;
                }
            }
            None => kept.push(det),
        }
    }
    kept
}

/// Duplicate test for [`dedup_detections`]: same family+id and (homography)
/// centers closer than half the mean of the two quads' diagonals — i.e. the
/// quads materially overlap. Distinct physical tags of the same id sit at
/// least a tag width apart.
fn is_duplicate(a: &Detection, b: &Detection) -> bool {
    if a._family_idx != b._family_idx || a.id != b.id {
        return false;
    }
    let diag = |q: &Quad| (q.corners[2] - q.corners[0]).length();
    let d = a.center - b.center;
    let thresh = 0.25 * (diag(&a.quad) + diag(&b.quad)); // half the mean diagonal
    d.dot(d) < thresh * thresh
}

/// Refines the edges of a quadrilateral in the image by adjusting its corners based on local image gradients.
///
/// # Arguments
///
/// * `src` - Reference to the grayscale source image.
/// * `quad` - Mutable reference to the quadrilateral to refine.
// TODO: Consider moving this somewhere in kornia-imgproc.
fn refine_edges(src: &Image<u8, 1>, quad: &mut Quad, range: f32) {
    let src_slice = src.as_slice();
    // `f64`: far from the image origin, `f32` sums of squared coordinates lose the
    // small variance of a short edge and tilt its line.
    let corners = quad.corners.map(|c| [f64::from(c.x), f64::from(c.y)]);
    let range = f64::from(range);
    let mut lines: [[f64; 4]; 4] = Default::default();

    // Bilinear sample at an image position, where the centre of pixel (0, 0) is (0.5, 0.5).
    // `None` if a neighbour lies outside the image. The casts truncate, so from -0.5 to 0.5 the
    // first two pixels are extrapolated and an edge near the left or top border keeps its samples.
    let sample = |x: f64, y: f64| -> Option<f64> {
        let (x, y) = (x - 0.5, y - 0.5);
        let (xi, yi) = (x as isize, y as isize);
        // Not `xi + 1 >= width`: far outside the image the cast gives `isize::MAX`.
        if xi < 0 || yi < 0 || xi >= src.width() as isize - 1 || yi >= src.height() as isize - 1 {
            return None;
        }
        let (a, b) = (x - xi as f64, y - yi as f64);
        let i = yi as usize * src.width() + xi as usize;
        let pixel = |i: usize| f64::from(src_slice[i]);
        Some(
            (1.0 - a) * (1.0 - b) * pixel(i)
                + a * (1.0 - b) * pixel(i + 1)
                + (1.0 - a) * b * pixel(i + src.width())
                + a * b * pixel(i + src.width() + 1),
        )
    };

    (0..4).for_each(|edge| {
        let a = edge;
        let b = (edge + 1) & 3;

        let mut nx = corners[b][1] - corners[a][1];
        let mut ny = -corners[b][0] + corners[a][0];

        let mag = (nx * nx + ny * ny).sqrt();
        nx /= mag;
        ny /= mag;

        if quad.reversed_border {
            nx = -nx;
            ny = -ny;
        }

        let nsamples = 16.max((mag / 8.0) as usize);

        let mut mx = 0.0;
        let mut my = 0.0;
        let mut mxx = 0.0;
        let mut mxy = 0.0;
        let mut myy = 0.0;
        let mut n = 0.0;

        (0..nsamples).for_each(|s| {
            let alpha = (1 + s) as f64 / (nsamples + 1) as f64;
            // Exact along an axis-aligned edge.
            let x0 = corners[b][0] + alpha * (corners[a][0] - corners[b][0]);
            let y0 = corners[b][1] + alpha * (corners[a][1] - corners[b][1]);

            let mut mn = 0.0;
            let mut m_count = 0.0;

            // D4 fix: search range is passed in as `range` (C uses quad_decimate + 1).
            const STEPS_PER_UNIT: usize = 4;
            const STEP_LENGTH: f64 = 1.0 / STEPS_PER_UNIT as f64;
            let max_steps: usize = (2.0 * range / STEP_LENGTH).round() as usize + 1;

            const GRANGE: f64 = 1.0;

            (0..max_steps).for_each(|step| {
                let n = -range + STEP_LENGTH * step as f64;

                let Some(g1) = sample(x0 + (n + GRANGE) * nx, y0 + (n + GRANGE) * ny) else {
                    return;
                };
                let Some(g2) = sample(x0 + (n - GRANGE) * nx, y0 + (n - GRANGE) * ny) else {
                    return;
                };

                // Match C: reject samples where the gradient is "backwards".
                // With outward-pointing normal (screen-CW winding), g1 is on the bright
                // outer border and g2 is on the dark interior, so g1 >= g2 for valid edges.
                if g1 < g2 {
                    return;
                }

                let weight = (g2 - g1).powi(2);

                mn += weight * n;
                m_count += weight;
            });

            if m_count <= 0.0 {
                return;
            }

            let n0 = mn / m_count;

            let best_x = x0 + n0 * nx;
            let best_y = y0 + n0 * ny;

            mx += best_x;
            my += best_y;
            mxx += best_x * best_x;
            mxy += best_x * best_y;
            myy += best_y * best_y;
            n += 1.0;
        });

        let ex = mx / n;
        let ey = my / n;
        let cxx = mxx / n - ex * ex;
        let cxy = mxy / n - ex * ey;
        let cyy = myy / n - ey * ey;

        let normal_theta = 0.5 * (-2.0 * cxy).atan2(cyy - cxx);
        lines[edge] = [ex, ey, normal_theta.cos(), normal_theta.sin()];
    });

    // Now refit the corners of the quad
    (0..4).for_each(|i| {
        let a00 = lines[i][3];
        let a01 = -lines[(i + 1) & 3][3];
        let a10 = -lines[i][2];
        let a11 = lines[(i + 1) & 3][2];
        let b0 = -lines[i][0] + lines[(i + 1) & 3][0];
        let b1 = -lines[i][1] + lines[(i + 1) & 3][1];

        let det = a00 * a11 - a10 * a01;

        if det.abs() > 0.001 {
            let w00 = a11 / det;
            let w01 = -a01 / det;

            let l0 = w00 * b0 + w01 * b1;

            quad.corners[(i + 1) & 3].x = (lines[i][0] + l0 * a00) as f32;
            quad.corners[(i + 1) & 3].y = (lines[i][1] + l0 * a10) as f32;
        }
    });
}

/// Decodes a tag from a given quadrilateral in the image, using the provided tag family and quick decode table.
///
/// # Arguments
///
/// * `src` - Reference to the grayscale source image.
/// * `tag_family` - Reference to the tag family used for decoding.
/// * `quad` - Reference to the quadrilateral representing the tag in the image.
/// * `decode_sharpening` - Sharpening factor applied during decoding.
/// * `entry` - Mutable reference to a `QuickDecodeEntry` to store the decoding result.
/// * `gray_model_pair` - A mutable reference to a `GrayModelPair`.
/// * `sharpening_buffer` - Reusable scratch buffer for Laplacian sharpening.
///
/// # Returns
///
/// Returns `Some(f32)` containing the decision margin if decoding is successful, or `None` otherwise.
fn quad_decode(
    src: &Image<u8, 1>,
    tag_family: &TagFamily,
    quad: &Quad,
    decode_sharpening: f32,
    entry: &mut QuickDecodeEntry,
    gray_model_pair: &mut GrayModelPair,
    sharpening_buffer: &mut SharpeningBuffer,
) -> Option<f32> {
    struct Pattern {
        start_x: f32,
        start_y: f32,
        step_x: f32,
        step_y: f32,
        is_white: bool,
    }

    #[rustfmt::skip]
    let patterns = [
        // left white column
        Pattern {
            start_x: -0.5,
            start_y: 0.5,
            step_x: 0.0,
            step_y: 1.0,
            is_white: true
        },

        // left black column
        Pattern {
            start_x: 0.5,
            start_y: 0.5,
            step_x: 0.0,
            step_y: 1.0,
            is_white: false
        },

        // right white column
        Pattern {
            start_x: tag_family.width_at_border as f32 + 0.5,
            start_y: 0.5,
            step_x: 0.0,
            step_y: 1.0,
            is_white: true,
        },

        // right black column
        Pattern {
            start_x: tag_family.width_at_border as f32 - 0.5,
            start_y: 0.5,
            step_x: 0.0,
            step_y: 1.0,
            is_white: false,
        },

        // top white row
        Pattern {
            start_x: 0.5,
            start_y: -0.5,
            step_x: 1.0,
            step_y: 0.0,
            is_white: true,
        },

        // top black row
        Pattern {
            start_x: 0.5,
            start_y: 0.5,
            step_x: 1.0,
            step_y: 0.0,
            is_white: false
        },

        // bottom white row
        Pattern {
            start_x: 0.5,
            start_y: tag_family.width_at_border as f32 + 0.5,
            step_x: 1.0,
            step_y: 0.0,
            is_white: true,
        },

        // bottom black row
        Pattern {
            start_x: 0.5,
            start_y: tag_family.width_at_border as f32 - 0.5,
            step_x: 1.0,
            step_y: 0.0,
            is_white: false,
        }
    ];

    let src_slice = src.as_slice();

    patterns.iter().for_each(|pattern| {
        (0..tag_family.width_at_border).for_each(|i| {
            let tagx01 =
                (pattern.start_x + i as f32 * pattern.step_x) / tag_family.width_at_border as f32;
            let tagy01 =
                (pattern.start_y + i as f32 * pattern.step_y) / tag_family.width_at_border as f32;

            let tagx = 2.0 * (tagx01 - 0.5);
            let tagy = 2.0 * (tagy01 - 0.5);

            let p = quad.homography_project(tagx, tagy);

            if p.x.trunc() < 0.0 || p.y.trunc() < 0.0 {
                return;
            }

            let px = p.x as usize;
            let py = p.y as usize;

            if px >= src.width() || py >= src.height() {
                return;
            }

            let v = src_slice[py * src.width() + px] as f32;

            if pattern.is_white {
                gray_model_pair.white_model.add(tagx, tagy, v);
            } else {
                gray_model_pair.black_model.add(tagx, tagy, v);
            }
        });
    });

    if gray_model_pair.white_model.solve().is_err() {
        return None;
    }
    if tag_family.width_at_border > 1 {
        if gray_model_pair.black_model.solve().is_err() {
            return None;
        }
    } else {
        gray_model_pair.black_model.c.x = 0.0;
        gray_model_pair.black_model.c.y = 0.0;
        gray_model_pair.black_model.c.z = gray_model_pair.black_model.b.z / 4.0;
    }

    let white00 = gray_model_pair.white_model.interpolate(0.0, 0.0);
    let black00 = gray_model_pair.black_model.interpolate(0.0, 0.0);

    if (white00 - black00 < 0.0) != tag_family.reversed_border {
        return None;
    }

    sharpening_buffer.prepare(tag_family.total_width * tag_family.total_width);

    let mut black_score = 0f32;
    let mut white_score = 0f32;
    let mut black_score_count = 1usize;
    let mut white_score_count = 1usize;

    let min_coord = (tag_family.width_at_border as isize - tag_family.total_width as isize) / 2;

    (0..tag_family.nbits).for_each(|i| {
        let bit_x = tag_family.bit_x[i];
        let bit_y = tag_family.bit_y[i];

        let tag_x01 = (bit_x as f32 + 0.5) / tag_family.width_at_border as f32;
        let tag_y01 = (bit_y as f32 + 0.5) / tag_family.width_at_border as f32;

        let tag_x = 2.0 * (tag_x01 - 0.5);
        let tag_y = 2.0 * (tag_y01 - 0.5);

        let p = quad.homography_project(tag_x, tag_y);

        let Some(v) = value_for_pixel(src, p) else {
            return;
        };

        let thresh = (gray_model_pair.black_model.interpolate(tag_x, tag_y)
            + gray_model_pair.white_model.interpolate(tag_x, tag_y))
            / 2.0;

        sharpening_buffer.values[(tag_family.total_width as isize * (bit_y as isize - min_coord)
            + bit_x as isize
            - min_coord) as usize] = v - thresh;
    });

    sharpen(sharpening_buffer, decode_sharpening, tag_family.total_width);

    let mut rcode = 0usize;
    (0..tag_family.nbits).for_each(|i| {
        let bit_y = tag_family.bit_y[i];
        let bit_x = tag_family.bit_x[i];

        rcode <<= 1;

        let v = sharpening_buffer.values[((bit_y as isize - min_coord)
            * tag_family.total_width as isize
            + bit_x as isize
            - min_coord) as usize];

        if v > 0.0 {
            white_score += v;
            white_score_count += 1;
            rcode |= 1;
        } else {
            black_score -= v;
            black_score_count += 1;
        }
    });

    quick_decode_codeword(tag_family, rcode, entry);

    Some((white_score / white_score_count as f32).min(black_score / black_score_count as f32))
}
/// Applies a sharpening filter to the input values using a Laplacian kernel.
///
/// # Arguments
///
/// * `sharpening_buffer` - Mutable reference of `SharpeningBuffer`.
/// * `decode_sharpening` - The sharpening factor to apply.
/// * `size` - The width and height of the square buffer.
pub fn sharpen(sharpening_buffer: &mut SharpeningBuffer, decode_sharpening: f32, size: usize) {
    #[rustfmt::skip]
    const KERNEL: [f32; 9] = [
         0.0, -1.0,  0.0,
        -1.0,  4.0, -1.0,
         0.0, -1.0,  0.0,
    ];

    (0..size).for_each(|y| {
        let idy = y * size;

        (0..size).for_each(|x| {
            let idx = idy + x;
            sharpening_buffer.sharpened[idx] = 0.0;

            (0..3).for_each(|i| {
                let yi = y + i;

                if yi == 0 || (yi - 1) > size - 1 {
                    return;
                }

                let kernel_row_offset = 3 * i;
                let buffer_row_offset = (yi - 1) * size;

                (0..3).for_each(|j| {
                    let xj = x + j;
                    if xj == 0 || (xj - 1) > size - 1 {
                        return;
                    }

                    sharpening_buffer.sharpened[idx] += sharpening_buffer.values
                        [buffer_row_offset + (xj - 1)]
                        * KERNEL[kernel_row_offset + j];
                });
            });
        });
    });

    sharpening_buffer
        .values
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| {
            *v += decode_sharpening * sharpening_buffer.sharpened[i];
        });
}

/// Attempts to decode a codeword using the quick decode table for the given tag family.
///
/// # Arguments
///
/// * `tag_family` - Reference to the tag family containing the quick decode table.
/// * `rcode` - The codeword to look up.
/// * `entry` - Mutable reference to a `QuickDecodeEntry` to store the result.
fn quick_decode_codeword(tag_family: &TagFamily, mut rcode: usize, entry: &mut QuickDecodeEntry) {
    let _orig = rcode;
    if let ControlFlow::Break(_) = (0..4).try_for_each(|ridx| {
        if let Some(mut decoded) = tag_family.quick_decode.decode(rcode, &tag_family.code_data) {
            decoded.rotation = ridx as u8;
            *entry = decoded;

            return ControlFlow::Break(());
        }

        rcode = rotate_90(rcode, tag_family.nbits);

        ControlFlow::Continue(())
    }) {
        return;
    }

    entry.rcode = 0;
    entry.id = u16::MAX;
    entry.hamming = 255;
    entry.rotation = 0;
}

/// Rotates the bits of a codeword by 90 degrees for tag decoding.
///
/// # Arguments
///
/// * `w` - The codeword to rotate.
/// * `num_bits` - The number of bits in the codeword.
///
/// # Returns
///
/// The rotated codeword as a `usize`.
fn rotate_90(mut w: usize, num_bits: usize) -> usize {
    let mut p = num_bits;
    let mut l = 0;

    if num_bits % 4 == 1 {
        p -= 1;
        l = 1;
    }

    w = ((w >> l) << (p / 4 + l)) | (w >> (3 * p / 4 + l) << l) | (w & l);
    w &= (1 << num_bits) - 1;

    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{family::TagFamilyKind, DecodeTagsConfig};
    use crate::{
        quad::fit_quads,
        segmentation::{find_connected_components, find_gradient_clusters},
        threshold::{adaptive_threshold, TileMinMax},
        union_find::UnionFind,
        utils::Pixel,
    };
    use kornia_algebra::Vec2F32;
    use kornia_image::ImageSize;

    const EPSILON: f32 = 0.0001;

    fn det_at(x: f32, y: f32, size: f32, id: u16, margin: f32) -> Detection {
        let h = size * 0.5;
        let quad = Quad {
            corners: [
                Vec2F32::new(x - h, y + h),
                Vec2F32::new(x + h, y + h),
                Vec2F32::new(x + h, y - h),
                Vec2F32::new(x - h, y - h),
            ],
            ..Default::default()
        };
        Detection {
            _family_idx: 0,
            tag_family_kind: TagFamilyKind::Tag36H11,
            id,
            hamming: 0,
            decision_margin: margin,
            center: Vec2F32::new(x, y),
            quad,
        }
    }

    /// Repeated ids at distinct locations are distinct physical tags and must
    /// all survive dedup; overlapping same-id quads collapse to the best one.
    #[test]
    fn dedup_keeps_repeated_ids_merges_overlaps() {
        let dets = vec![
            det_at(100.0, 100.0, 40.0, 0, 50.0), // tag A
            det_at(102.0, 101.0, 40.0, 0, 80.0), // overlaps A, better margin
            det_at(300.0, 100.0, 40.0, 0, 60.0), // same id, far away: distinct tag B
            det_at(100.0, 300.0, 40.0, 7, 60.0), // different id entirely
        ];
        let mut out = dedup_detections(dets);
        out.sort_by_key(|a| (a.id, a.center.x as i32));
        assert_eq!(out.len(), 3, "two id-0 tags + one id-7 tag");
        assert_eq!(out[0].id, 0);
        assert_eq!(
            out[0].decision_margin, 80.0,
            "overlap kept the better margin"
        );
        assert_eq!(out[1].id, 0);
        assert_eq!(out[1].center.x, 300.0);
        assert_eq!(out[2].id, 7);
    }

    #[test]
    fn test_decode_tags() -> Result<(), Box<dyn std::error::Error>> {
        let mut config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;
        config.downscale_factor = 1;
        let src = crate::fixtures::tag_image()?;

        let mut bin = Image::from_size_val(src.size(), Pixel::Skip)?;
        let mut tile_min_max = TileMinMax::new(bin.size(), 4);
        let mut uf = UnionFind::new(bin.as_slice().len());
        adaptive_threshold(&src, &mut bin, &mut tile_min_max, 20)?;
        find_connected_components(&bin, &mut uf)?;
        let clusters = find_gradient_clusters(&bin, &uf);

        let mut quads = fit_quads(&bin, &[clusters], &config);

        for quad in &mut quads {
            for corner in &mut quad.corners {
                corner.x = corner.x.round();
                corner.y = corner.y.round();
            }
        }

        let tag_families: Vec<(TagFamilyKind, TagFamily)> = config
            .tag_families
            .iter()
            .filter_map(|kind| {
                TagFamily::try_from(kind)
                    .ok()
                    .map(|family| (kind.clone(), family))
            })
            .collect();

        // downscale_factor=1 → range = 1+1 = 2.0 (no decimation, same as C default).
        let refine_edges_range = config.downscale_factor as f32 + 1.0;
        let tags = decode_tags(
            &src,
            &mut quads,
            &tag_families,
            config.refine_edges_enabled,
            config.decode_sharpening,
            refine_edges_range,
        );

        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].id, 23);
        assert!((tags[0].center.x - 15.0).abs() < 0.5);
        assert!((tags[0].center.y - 15.0).abs() < 0.5);
        assert_eq!(tags[0].hamming, 0);
        assert_eq!(tags[0].tag_family_kind, TagFamilyKind::Tag36H11);

        Ok(())
    }

    #[test]
    fn test_estimate_pose_frontal_is_identity() -> Result<(), Box<dyn std::error::Error>> {
        // A frontal, axis-aligned tag must recover a rotation ≈ identity. This guards
        // against the corner/object-point ordering mismatch that otherwise rotated the
        // recovered pose 90° in-plane (x_axis.x would be ~0 instead of ~1).
        let mut config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;
        config.downscale_factor = 1;
        let src = crate::fixtures::tag_image()?;
        let mut decoder = crate::AprilTagDecoder::new(config, src.size())?;
        let dets = decoder.decode(&src)?;
        assert_eq!(dets.len(), 1);

        let cam = kornia_3d::camera::PinholeCamera {
            fx: 600.0,
            fy: 600.0,
            cx: src.width() as f64 / 2.0,
            cy: src.height() as f64 / 2.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let r = dets[0].estimate_pose(&cam, 0.1, 50)?.best.pose.rotation;
        assert!(
            r.x_axis.x > 0.9,
            "in-plane rotation? x_axis.x = {}",
            r.x_axis.x
        );
        assert!(r.y_axis.y > 0.9, "y_axis.y = {}", r.y_axis.y);
        assert!(
            r.z_axis.z > 0.9,
            "tag not facing camera: z_axis.z = {}",
            r.z_axis.z
        );
        Ok(())
    }

    #[test]
    fn test_gray_model() {
        let mut gm = GrayModel::default();

        gm.add(10.0, 10.0, 5.0);
        let expected_add_gm = GrayModel {
            a: Mat3F32::from_cols_array(&[
                100.0, 100.0, 10.0, // col 0
                0.0, 100.0, 10.0, // col 1
                0.0, 0.0, 1.0, // col 2
            ]),
            b: kornia_algebra::Vec3F32::new(50.0, 50.0, 5.0),
            c: kornia_algebra::Vec3F32::ZERO,
        };

        assert_eq!(gm.a, expected_add_gm.a);
        assert_eq!(gm.b, expected_add_gm.b);
        assert_eq!(gm.c, expected_add_gm.c);

        gm.add(7.0, 15.0, 3.0);
        let _ = gm.solve();
        let expected_solve_gm = GrayModel {
            a: Mat3F32::from_cols_array(&[
                149.0, 205.0, 17.0, // col 0
                0.0, 325.0, 25.0, // col 1
                0.0, 0.0, 2.0, // col 2
            ]),
            b: kornia_algebra::Vec3F32::new(71.0, 95.0, 8.0),
            c: kornia_algebra::Vec3F32::new(0.562500, -0.062500, 0.0),
        };

        const EPSILON: f32 = 1e-5;

        // Check A
        let diff_a = gm.a - expected_solve_gm.a;
        assert!(diff_a.x_axis.x.abs() < EPSILON);
        assert!(diff_a.x_axis.y.abs() < EPSILON);
        assert!(diff_a.x_axis.z.abs() < EPSILON);
        assert!(diff_a.y_axis.x.abs() < EPSILON);
        assert!(diff_a.y_axis.y.abs() < EPSILON);
        assert!(diff_a.y_axis.z.abs() < EPSILON);
        assert!(diff_a.z_axis.x.abs() < EPSILON);
        assert!(diff_a.z_axis.y.abs() < EPSILON);
        assert!(diff_a.z_axis.z.abs() < EPSILON);

        // Check B
        let diff_b = gm.b - expected_solve_gm.b;
        assert!(diff_b.x.abs() < EPSILON);
        assert!(diff_b.y.abs() < EPSILON);
        assert!(diff_b.z.abs() < EPSILON);

        // Check C
        assert!((gm.c.x - expected_solve_gm.c.x).abs() < EPSILON); // Account for precision errors
        assert!((gm.c.y - expected_solve_gm.c.y).abs() < EPSILON);
        assert!((gm.c.z - expected_solve_gm.c.z).abs() < EPSILON);

        assert!((gm.interpolate(5.0, 3.0) - 2.62500).abs() < EPSILON);

        let mut pair = GrayModelPair {
            white_model: gm,
            black_model: expected_add_gm,
        };
        pair.reset();

        assert_eq!(pair, GrayModelPair::default())
    }

    #[test]
    fn test_refine_edges() -> Result<(), Box<dyn std::error::Error>> {
        let src = crate::fixtures::tag_image()?;

        let mut quad = Quad {
            corners: [
                kornia_algebra::Vec2F32::new(25.0, 5.0),
                kornia_algebra::Vec2F32::new(25.0, 25.0),
                kornia_algebra::Vec2F32::new(5.0, 25.0),
                kornia_algebra::Vec2F32::new(5.0, 5.0),
            ],
            reversed_border: false,
            homography: Mat3F32::IDENTITY,
        };

        // Pass range=2.0 (no decimation → downscale_factor=1 → range = 1+1 = 2.0).
        refine_edges(&src, &mut quad, 2.0);
        // The search stops 2 px from the start, before the far half of the edge response at 3
        // and 27, so the corners land 12/31 px inside the tag.
        let expected_corners = [
            Vec2F32::new(26.612904, 3.387097),
            Vec2F32::new(26.612904, 26.612904),
            Vec2F32::new(3.387097, 26.612904),
            Vec2F32::new(3.387097, 3.387097),
        ];

        for (i, expected) in expected_corners.iter().enumerate() {
            assert!(
                (quad.corners[i].x - expected.x).abs() <= EPSILON,
                "Got {}, Expected {}",
                quad.corners[i].x,
                expected.x
            );
            assert!(
                (quad.corners[i].y - expected.y).abs() <= EPSILON,
                "Got {}, Expected {}",
                quad.corners[i].y,
                expected.y
            );
        }
        Ok(())
    }

    /// An axis-aligned square with edges on and between pixel boundaries, 2.5 or 3 px from the
    /// image border, gives back its exact corners.
    ///
    /// Between pixel centres the sampled intensity is a straight ramp, so the edge response is
    /// symmetric about the drawn edge and its mean is the edge itself. Reading the nearest pixel
    /// instead puts every edge 1/8 px too far left or up: at the edge x = 50 the pixels one step
    /// to each side differ for the quarter-pixel positions 49, 49.25, ..., 50.75, whose mean is
    /// 49.875.
    #[test]
    fn refine_edges_finds_sub_pixel_edges() {
        let size = ImageSize {
            width: 53,
            height: 55,
        };
        let (left, top, right, bottom) = (2.5f32, 2.5, 50.0, 52.0);
        // The part of pixel `i` that lies between `low` and `high`.
        let cover = |i: usize, low: f32, high: f32| {
            ((i as f32 + 1.0).min(high) - (i as f32).max(low)).max(0.0)
        };
        let pixels = (0..size.width * size.height)
            .map(|i| {
                let (x, y) = (i % size.width, i / size.width);
                (200.0 - 200.0 * cover(x, left, right) * cover(y, top, bottom)) as u8
            })
            .collect();
        let src = Image::<u8, 1>::new(size, pixels).unwrap();

        let drawn = [(right, top), (right, bottom), (left, bottom), (left, top)]
            .map(|(x, y)| Vec2F32::new(x, y));
        let mut quad = Quad {
            corners: drawn.map(|corner| corner + Vec2F32::new(0.5, -0.5)),
            reversed_border: false,
            homography: Mat3F32::IDENTITY,
        };
        refine_edges(&src, &mut quad, 3.0);

        for (corner, drawn) in quad.corners.iter().zip(&drawn) {
            let error = (*corner - *drawn).length();
            assert!(error < 1e-4, "{corner:?}, drawn {drawn:?}");
        }
    }

    /// Samples far outside the image are skipped. No edge has a sample then, so the corners stay.
    #[test]
    fn refine_edges_skips_samples_far_outside_the_image() {
        let size = ImageSize {
            width: 50,
            height: 50,
        };
        let src = Image::from_size_val(size, 220u8).unwrap();
        let along = [10.0, 20.0, 30.0, 40.0];
        for corners in [
            along.map(|y| Vec2F32::new(1e30, y)),
            along.map(|x| Vec2F32::new(x, 1e30)),
        ] {
            let mut quad = Quad {
                corners,
                reversed_border: false,
                homography: Mat3F32::IDENTITY,
            };
            refine_edges(&src, &mut quad, 3.0);
            assert_eq!(quad.corners, corners);
        }
    }

    /// A 40 px square gives the same corners, close to the drawn ones, wherever it
    /// lies in the image.
    #[test]
    fn refine_edges_does_not_depend_on_the_image_position() {
        let size = ImageSize {
            width: 4000,
            height: 3000,
        };
        let mut src = Image::from_size_val(size, 220u8).unwrap();

        // 0 is the axis-aligned case.
        let angles = std::iter::once(0.0).chain((0..8).map(|step| 0.1 + 0.19 * step as f32));
        for angle in angles {
            let (sin, cos) = angle.sin_cos();
            let corners = [(20.0, -20.0), (20.0, 20.0), (-20.0, 20.0), (-20.0, -20.0)]
                .map(|(x, y)| Vec2F32::new(40.0 + x * cos - y * sin, 40.0 + x * sin + y * cos));

            let [near, far] = [(0, 0), (3800, 2800)].map(|(left, top)| {
                // Each pixel is the mean of 8x8 samples of the square.
                for (y, x) in (0..80).flat_map(|y| (0..80).map(move |x| (y, x))) {
                    let dark = (0..64)
                        .filter(|s| {
                            let dx = x as f32 + ((s % 8) as f32 + 0.5) / 8.0 - 40.0;
                            let dy = y as f32 + ((s / 8) as f32 + 0.5) / 8.0 - 40.0;
                            (dx * cos + dy * sin).abs() < 20.0 && (dy * cos - dx * sin).abs() < 20.0
                        })
                        .count();
                    src.as_slice_mut()[(top + y) * size.width + left + x] =
                        (220 - 190 * dark / 64) as u8;
                }
                let origin = Vec2F32::new(left as f32, top as f32);
                let mut quad = Quad {
                    // Start half a pixel off, so that the refinement has to move the corners.
                    corners: corners.map(|corner| origin + corner + Vec2F32::new(0.5, -0.5)),
                    reversed_border: false,
                    homography: Mat3F32::IDENTITY,
                };
                refine_edges(&src, &mut quad, 3.0);
                quad.corners.map(|corner| corner - origin)
            });

            for ((near, far), drawn) in near.iter().zip(&far).zip(&corners) {
                let (shift, error) = ((*near - *far).length(), (*far - *drawn).length());
                assert!(shift < 0.001, "angle {angle}: {near:?} near, {far:?} far");
                assert!(error < 0.05, "angle {angle}: {far:?} far, drawn {drawn:?}");
            }
        }
    }

    #[test]
    fn test_quad_decode() -> Result<(), Box<dyn std::error::Error>> {
        let tag_family = TagFamily::tag36_h11()?;
        let src = crate::fixtures::tag_image()?;

        let quad = Quad {
            corners: [
                Vec2F32::new(26.612904, 3.387097),
                Vec2F32::new(26.612904, 26.612904),
                Vec2F32::new(3.387097, 26.612904),
                Vec2F32::new(3.387097, 3.387096),
            ],
            reversed_border: false,
            homography: Mat3F32::from_cols_array(&[
                -0.0, 11.612904, -0.0, // col 0
                -11.612904, -0.000001, -0.0, // col 1
                15.0, 15.0, 1.0, // col 2
            ]),
        };

        let mut entry = QuickDecodeEntry::default();
        let mut gray_model_pair = GrayModelPair::default();
        let mut sharpening_buffer = SharpeningBuffer::new(0);

        let d = quad_decode(
            &src,
            &tag_family,
            &quad,
            0.25,
            &mut entry,
            &mut gray_model_pair,
            &mut sharpening_buffer,
        );

        assert_eq!(d, Some(239.0625));

        Ok(())
    }

    #[test]
    fn test_sharpen() {
        let mut sharpening_buffer = SharpeningBuffer {
            values: vec![
                255.0, 255.0, 127.0, 0.0, 0.0, 0.0, 0.0, -1.0, 127.0, 63.75, 0.0, 63.75, 127.5,
                -1.0, 127.5, 127.5,
            ],
            sharpened: vec![0.0; 16],
        };

        sharpen(&mut sharpening_buffer, 0.25, 4);
        let expected_values = [
            446.25, 414.5, 190.25, -31.5, -95.5, -79.6875, -31.5, -17.9375, 206.1875, 96.0, -63.75,
            95.875, 223.5, -81.6875, 223.375, 207.1875,
        ];

        assert_eq!(sharpening_buffer.values, expected_values)
    }

    #[test]
    fn test_quick_decode_codeword() -> Result<(), Box<dyn std::error::Error>> {
        let tag_family = TagFamily::tag36_h11()?;
        let rcode = 52087007497;

        let mut quick_decode_entry = QuickDecodeEntry::default();
        quick_decode_codeword(&tag_family, rcode, &mut quick_decode_entry);

        let expected_decode_entry = QuickDecodeEntry {
            rcode: 52087007497,
            id: 85,
            hamming: 2,
            rotation: 0,
        };

        assert_eq!(quick_decode_entry, expected_decode_entry);
        Ok(())
    }

    /// The code tables of the families whose image sweeps in `lib.rs` are sampled.
    ///
    /// Two checks stand in for the full sweep, which decoded one image per id: every code
    /// decodes to its own id through the quick-decode table, unrotated and with no bit errors,
    /// and each table still hashes to the FNV-1a value it had when the full sweep last passed
    /// on it, so an edit to an id the sample skips cannot go unnoticed. After a deliberate table
    /// edit, pass `None` instead of `Some(SAMPLED_IDS)` to the four sampled `test_tags` calls in
    /// `lib.rs`, run the full sweep, and pin the new values only once it passes.
    #[test]
    fn every_code_of_the_sampled_families_decodes_to_its_id(
    ) -> Result<(), Box<dyn std::error::Error>> {
        for (kind, len, fnv) in [
            (
                TagFamilyKind::TagCircle49H12,
                65535,
                0x701b_9a22_538e_59bf_u64,
            ),
            (TagFamilyKind::TagCustom48H12, 42211, 0x3382_4c85_20fa_125e),
            (TagFamilyKind::TagStandard41H12, 2115, 0x901b_33b4_7849_524d),
            (
                TagFamilyKind::TagStandard52H13,
                48714,
                0x6162_ec50_5c69_f313,
            ),
        ] {
            let family = TagFamily::try_from(&kind)?;
            let hash = family
                .code_data
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |h, &w| {
                    (w as u64).to_le_bytes().iter().fold(h, |h, &b| {
                        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
                    })
                });
            assert_eq!(
                (family.code_data.len(), hash),
                (len, fnv),
                "{kind:?} code table"
            );
            let mut entry = QuickDecodeEntry::default();
            for (id, &code) in family.code_data.iter().enumerate() {
                quick_decode_codeword(&family, code, &mut entry);
                assert_eq!(
                    (usize::from(entry.id), entry.hamming, entry.rotation),
                    (id, 0, 0),
                    "{kind:?} code {id}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_rotate_90() {
        assert_eq!(rotate_90(52087007497, 36), 5390865284);
        assert_eq!(rotate_90(42087007497, 36), 39351620409)
    }

    #[test]
    fn test_gray_model_solve_failure() {
        let mut model = GrayModel::default();

        // Add redundant or insufficient points to create a singular matrix
        // For example, adding the same point multiple times or points that are collinear
        model.add(0.0, 0.0, 100.0);
        model.add(0.0, 0.0, 100.0);
        model.add(0.0, 0.0, 100.0);

        let result = model.solve();
        assert!(result.is_err());
        match result {
            Err(AprilTagError::GrayModelUnderdetermined) => {}
            _ => panic!("Expected GrayModelUnderdetermined error"),
        }
    }

    #[test]
    fn test_configurable_max_hamming() -> Result<(), Box<dyn std::error::Error>> {
        // Get the valid code for tag id 0
        let family = TagFamily::tag36_h11()?;
        let valid_code = family.code_data[0];

        // Flip 2 bits to create a code with hamming distance 2
        let code_with_2_errors = valid_code ^ 0b11;

        // With max_hamming=1, it should not decode
        let family = TagFamily::tag36_h11()?.with_max_hamming(1)?;
        assert_eq!(family.max_hamming(), 1);
        let mut entry = QuickDecodeEntry::default();
        quick_decode_codeword(&family, code_with_2_errors, &mut entry);
        assert_eq!(entry.id, u16::MAX); // Not found

        // With max_hamming=2 (default), it should decode
        let family = TagFamily::tag36_h11()?;
        assert_eq!(family.max_hamming(), 2);
        quick_decode_codeword(&family, code_with_2_errors, &mut entry);
        assert_eq!(entry.id, 0);
        assert_eq!(entry.hamming, 2);

        // Flip 1 bit - should decode with both max_hamming=1 and max_hamming=2
        let code_with_1_error = valid_code ^ 0b1;

        let family = TagFamily::tag36_h11()?.with_max_hamming(1)?;
        quick_decode_codeword(&family, code_with_1_error, &mut entry);
        assert_eq!(entry.id, 0);
        assert_eq!(entry.hamming, 1);

        let family = TagFamily::tag36_h11()?;
        quick_decode_codeword(&family, code_with_1_error, &mut entry);
        assert_eq!(entry.id, 0);
        assert_eq!(entry.hamming, 1);

        // Invalid max_hamming should return an error
        let result = TagFamily::tag36_h11()?.with_max_hamming(4);
        assert!(result.is_err());

        Ok(())
    }
}
